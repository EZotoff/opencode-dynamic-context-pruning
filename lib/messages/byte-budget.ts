import { createHash } from "node:crypto"
import type { SessionState, WithParts } from "../state"
import type { Logger } from "../logger"
import { isIgnoredUserMessage } from "./query"

const DEFAULT_HARD_LIMIT_BYTES = 2_097_152
const DEFAULT_RESERVE_BYTES = 262_144
const DEFAULT_SAFETY_BYTES = 32_768
const SAFE_CLAMP_TARGET_BYTES =
    DEFAULT_HARD_LIMIT_BYTES - DEFAULT_RESERVE_BYTES - DEFAULT_SAFETY_BYTES
const TOOL_OUTPUT_COMPACT_THRESHOLD_BYTES = 16 * 1024
const TOOL_ERROR_INPUT_COMPACT_THRESHOLD_BYTES = 4 * 1024
const RETAINED_OUTPUT_BODY_CAP_BYTES = 3 * 1024

export interface ByteBudgetOptions {
    maxPayloadBytes?: number | null
    hardLimitBytes?: number
    reserveBytes?: number
    safetyBytes?: number
    disableClamping?: boolean
}

export interface ByteBudgetResult {
    startingBytes: number
    endingBytes: number
    effectiveMaxPayloadBytes: number | null
    changed: boolean
    diagnostics: string[]
    reductionPasses: string[]
    affectedMessageRefs: string[]
    affectedCallIds: string[]
    failClosedReason: string | null
}

type ToolPart = Extract<WithParts["parts"][number], { type: "tool" }>
type TextPart = Extract<WithParts["parts"][number], { type: "text" }>

interface TextCandidate {
    messageIndex: number
    partIndex: number
    key: string
    bytes: number
    text: string
}

interface ErrorCandidate {
    messageIndex: number
    partIndex: number
    key: string
    errorText: string
}

interface MutableToolState {
    input?: unknown
    output?: unknown
    error?: string
}

interface ByteBudgetTelemetry {
    reductionPasses: Set<string>
    affectedMessageRefs: Set<string>
    affectedCallIds: Set<string>
}

const MAX_TELEMETRY_ITEMS = 12

export function measureMessagePayloadBytes(messages: WithParts[]): number {
    return Buffer.byteLength(JSON.stringify(messages), "utf8")
}

export function pruneByByteBudget(
    state: SessionState,
    logger: Logger,
    messages: WithParts[],
    options: ByteBudgetOptions,
): ByteBudgetResult {
    const maxPayloadBytes = options.maxPayloadBytes ?? null
    const startingBytes = measureMessagePayloadBytes(messages)
    const diagnostics: string[] = []
    const telemetry = createTelemetry()

    if (maxPayloadBytes === null || messages.length === 0) {
        return {
            startingBytes,
            endingBytes: startingBytes,
            effectiveMaxPayloadBytes: null,
            changed: false,
            diagnostics,
            reductionPasses: [],
            affectedMessageRefs: [],
            affectedCallIds: [],
            failClosedReason: null,
        }
    }

    const hardLimitBytes = options.hardLimitBytes ?? DEFAULT_HARD_LIMIT_BYTES
    const reserveBytes = options.reserveBytes ?? DEFAULT_RESERVE_BYTES
    const safetyBytes = options.safetyBytes ?? DEFAULT_SAFETY_BYTES
    const clampTarget = Math.max(65_536, hardLimitBytes - reserveBytes - safetyBytes)
    let effectiveMaxPayloadBytes = maxPayloadBytes

    if (maxPayloadBytes > hardLimitBytes && options.disableClamping !== true) {
        effectiveMaxPayloadBytes = clampTarget
        diagnostics.push("maxPayloadBytes clamped to safe target")
        logger.warn("Configured maxPayloadBytes exceeds hard limit; clamping effective target", {
            configuredMaxPayloadBytes: maxPayloadBytes,
            effectiveMaxPayloadBytes,
            hardLimitBytes,
            safeClampTargetBytes: clampTarget,
        })
    }

    if (startingBytes <= effectiveMaxPayloadBytes) {
        const failClosedReason =
            startingBytes > hardLimitBytes - reserveBytes ? "payload_budget_unachievable" : null
        if (startingBytes > hardLimitBytes - reserveBytes) {
            diagnostics.push("payload_budget_unachievable")
            logger.warn("payload_budget_unachievable", {
                startingBytes,
                effectiveMaxPayloadBytes,
                hardLimitBytes,
                reserveBytes,
                reductionPasses: [],
                affectedMessageRefs: [],
                affectedCallIds: [],
                failClosedReason,
            })
        }

        return {
            startingBytes,
            endingBytes: startingBytes,
            effectiveMaxPayloadBytes,
            changed: false,
            diagnostics,
            reductionPasses: [],
            affectedMessageRefs: [],
            affectedCallIds: [],
            failClosedReason,
        }
    }

    const frontierStartIndex = findFrontierStartIndex(messages)
    const latestUserMessage = frontierStartIndex < messages.length ? messages[frontierStartIndex] : null
    const latestUserBytes = latestUserMessage ? measureMessagePayloadBytes([latestUserMessage]) : 0
    const frontierBytes =
        frontierStartIndex < messages.length
            ? measureMessagePayloadBytes(messages.slice(frontierStartIndex))
            : 0

    if (latestUserBytes > effectiveMaxPayloadBytes || frontierBytes > effectiveMaxPayloadBytes) {
        const failClosedReason = "protected frontier exceeds maxPayloadBytes"
        diagnostics.push("protected frontier exceeds maxPayloadBytes")
        logger.warn("protected frontier exceeds maxPayloadBytes", {
            latestUserBytes,
            frontierBytes,
            effectiveMaxPayloadBytes,
            startingBytes,
            endingBytes: startingBytes,
            reductionPasses: [],
            affectedMessageRefs: [],
            affectedCallIds: [],
            failClosedReason,
        })

        return {
            startingBytes,
            endingBytes: startingBytes,
            effectiveMaxPayloadBytes,
            changed: false,
            diagnostics,
            reductionPasses: [],
            affectedMessageRefs: [],
            affectedCallIds: [],
            failClosedReason,
        }
    }

    collapseRepeatedScaffolds(state, messages, frontierStartIndex, telemetry)
    if (measureMessagePayloadBytes(messages) > effectiveMaxPayloadBytes) {
        collapseOlderTodoSnapshots(state, messages, frontierStartIndex, telemetry)
    }
    if (measureMessagePayloadBytes(messages) > effectiveMaxPayloadBytes) {
        collapseRepeatedErrorLoops(state, messages, frontierStartIndex, telemetry)
    }
    if (measureMessagePayloadBytes(messages) > effectiveMaxPayloadBytes) {
        compactCompletedToolOutputs(state, messages, frontierStartIndex, telemetry)
    }
    if (measureMessagePayloadBytes(messages) > effectiveMaxPayloadBytes) {
        compactErroredToolInputs(state, messages, frontierStartIndex, telemetry)
    }
    if (measureMessagePayloadBytes(messages) > effectiveMaxPayloadBytes) {
        collapseAssistantFiller(state, messages, frontierStartIndex, telemetry)
    }
    if (measureMessagePayloadBytes(messages) > effectiveMaxPayloadBytes) {
        removeOldNonProtectedMessages(state, messages, frontierStartIndex, effectiveMaxPayloadBytes, telemetry)
    }

    const endingBytes = measureMessagePayloadBytes(messages)
    const failClosedReason =
        endingBytes > effectiveMaxPayloadBytes || endingBytes > hardLimitBytes - reserveBytes
            ? "payload_budget_unachievable"
            : null

    if (endingBytes > effectiveMaxPayloadBytes || endingBytes > hardLimitBytes - reserveBytes) {
        diagnostics.push("payload_budget_unachievable")
        logger.warn("payload_budget_unachievable", {
            endingBytes,
            effectiveMaxPayloadBytes,
            hardLimitBytes,
            reserveBytes,
            frontierBytes,
            reductionPasses: summarizeTelemetry(telemetry.reductionPasses),
            affectedMessageRefs: summarizeTelemetry(telemetry.affectedMessageRefs),
            affectedCallIds: summarizeTelemetry(telemetry.affectedCallIds),
            failClosedReason,
        })
    }

    logger.info("Applied byte budget pruning", {
        startingBytes,
        endingBytes,
        effectiveMaxPayloadBytes,
        frontierStartIndex,
        diagnostics,
        reductionPasses: summarizeTelemetry(telemetry.reductionPasses),
        affectedMessageRefs: summarizeTelemetry(telemetry.affectedMessageRefs),
        affectedCallIds: summarizeTelemetry(telemetry.affectedCallIds),
        failClosedReason,
    })

    return {
        startingBytes,
        endingBytes,
        effectiveMaxPayloadBytes,
        changed: endingBytes !== startingBytes,
        diagnostics,
        reductionPasses: summarizeTelemetry(telemetry.reductionPasses),
        affectedMessageRefs: summarizeTelemetry(telemetry.affectedMessageRefs),
        affectedCallIds: summarizeTelemetry(telemetry.affectedCallIds),
        failClosedReason,
    }
}

function findFrontierStartIndex(messages: WithParts[]): number {
    for (let index = messages.length - 1; index >= 0; index--) {
        if (messages[index]?.info.role === "user" && !isIgnoredUserMessage(messages[index])) {
            return index
        }
    }

    return messages.length
}

function collapseRepeatedScaffolds(
    state: SessionState,
    messages: WithParts[],
    frontierStartIndex: number,
    telemetry: ByteBudgetTelemetry,
): void {
    const groups = new Map<string, TextCandidate[]>()

    for (let messageIndex = 0; messageIndex < frontierStartIndex; messageIndex++) {
        const message = messages[messageIndex]
        if (!message) {
            continue
        }

        for (let partIndex = 0; partIndex < message.parts.length; partIndex++) {
            const part = message.parts[partIndex]
            if (part?.type !== "text" || !isScaffoldText(part.text)) {
                continue
            }

            const bytes = byteLength(part.text)
            if (bytes <= 512) {
                continue
            }

            const messageRef = state.messageIds.byRawId.get(message.info.id) ?? message.info.id
            const key = `${message.info.role}:${normalizeScaffoldText(part.text)}`
            const existing = groups.get(key)
            const entry: TextCandidate = {
                messageIndex,
                partIndex,
                key: `${messageRef}:${partIndex}:${key}`,
                bytes,
                text: part.text,
            }
            if (existing) {
                existing.push(entry)
            } else {
                groups.set(key, [entry])
            }
        }
    }

    for (const entries of groups.values()) {
        if (entries.length < 2) {
            continue
        }

        for (let index = 0; index < entries.length - 1; index++) {
            const entry = entries[index]
            const part = getTextPart(messages, entry.messageIndex, entry.partIndex)
            if (!part) {
                continue
            }

            part.text = buildCollapsedTextMarker("Older repeated scaffold omitted", entry.text)
            recordTextMutation(state, telemetry, messages, entry.messageIndex, "collapseRepeatedScaffolds")
        }
    }
}

function collapseOlderTodoSnapshots(
    state: SessionState,
    messages: WithParts[],
    frontierStartIndex: number,
    telemetry: ByteBudgetTelemetry,
): void {
    const groups = new Map<string, Array<{ messageIndex: number; partIndex: number; payload: string }>>()

    for (let messageIndex = 0; messageIndex < frontierStartIndex; messageIndex++) {
        const message = messages[messageIndex]
        if (!message) {
            continue
        }

        for (let partIndex = 0; partIndex < message.parts.length; partIndex++) {
            const part = message.parts[partIndex]
            if (part?.type !== "tool") {
                continue
            }
            if (part.tool !== "todowrite" && part.tool !== "todoread") {
                continue
            }

            const toolState = getMutableToolState(part)
            const payload = stringifyUnknown(toolState.output ?? toolState.input)
            const normalized = normalizeWhitespace(payload)
            if (!normalized) {
                continue
            }

            const key = `${part.tool}:${normalized}`
            const existing = groups.get(key)
            const entry = { messageIndex, partIndex, payload }
            if (existing) {
                existing.push(entry)
            } else {
                groups.set(key, [entry])
            }
        }
    }

    for (const entries of groups.values()) {
        if (entries.length < 2) {
            continue
        }

        for (let index = 0; index < entries.length - 1; index++) {
            const entry = entries[index]
            const part = getToolPart(messages, entry.messageIndex, entry.partIndex)
            if (!part) {
                continue
            }

            const marker = buildCollapsedTextMarker("Older todo snapshot omitted; newest state retained", entry.payload)
            const toolState = getMutableToolState(part)
            if (part.state?.status === "completed") {
                toolState.output = marker
            }
            if (toolState.input !== undefined) {
                toolState.input = { snapshot: "older todo snapshot omitted", sha256: sha256(entry.payload) }
            }
            recordToolMutation(state, telemetry, messages, entry.messageIndex, entry.partIndex, "collapseOlderTodoSnapshots")
        }
    }
}

function collapseRepeatedErrorLoops(
    state: SessionState,
    messages: WithParts[],
    frontierStartIndex: number,
    telemetry: ByteBudgetTelemetry,
): void {
    const groups = new Map<string, ErrorCandidate[]>()

    for (let messageIndex = 0; messageIndex < frontierStartIndex; messageIndex++) {
        const message = messages[messageIndex]
        if (!message) {
            continue
        }

        for (let partIndex = 0; partIndex < message.parts.length; partIndex++) {
            const part = message.parts[partIndex]
            if (part?.type !== "tool" || part.state?.status !== "error") {
                continue
            }

            const toolState = getMutableToolState(part)
            const errorText = stringifyUnknown(toolState.error ?? toolState.output)
            const normalized = normalizeErrorSignature(errorText)
            if (!normalized) {
                continue
            }

            const existing = groups.get(normalized)
            const entry = { messageIndex, partIndex, key: normalized, errorText }
            if (existing) {
                existing.push(entry)
            } else {
                groups.set(normalized, [entry])
            }
        }
    }

    for (const entries of groups.values()) {
        if (entries.length < 2) {
            continue
        }

        entries.forEach((entry, index) => {
            const part = getToolPart(messages, entry.messageIndex, entry.partIndex)
            if (!part) {
                return
            }

            const preview = buildErrorPreview(part.tool, entry.errorText)
            const toolState = getMutableToolState(part)
            toolState.error =
                index === entries.length - 1 ? preview : `[Repeated error loop omitted]\n${preview}`
            if (toolState.input !== undefined) {
                toolState.input = compactErrorInput(part.tool, toolState.input, entry.errorText)
            }
            if (typeof toolState.output === "string") {
                toolState.output = preview
            }
            recordToolMutation(state, telemetry, messages, entry.messageIndex, entry.partIndex, "collapseRepeatedErrorLoops")
        })
    }
}

function compactCompletedToolOutputs(
    state: SessionState,
    messages: WithParts[],
    frontierStartIndex: number,
    telemetry: ByteBudgetTelemetry,
): void {
    for (let messageIndex = 0; messageIndex < frontierStartIndex; messageIndex++) {
        const message = messages[messageIndex]
        if (!message) {
            continue
        }

        for (let partIndex = 0; partIndex < message.parts.length; partIndex++) {
            const part = message.parts[partIndex]
            if (part?.type !== "tool" || part.state?.status !== "completed") {
                continue
            }

            const toolState = getMutableToolState(part)
            const outputText = stringifyUnknown(toolState.output)
            if (byteLength(outputText) <= TOOL_OUTPUT_COMPACT_THRESHOLD_BYTES) {
                continue
            }

            toolState.output = compactToolOutput(outputText)
            recordToolMutation(state, telemetry, messages, messageIndex, partIndex, "compactCompletedToolOutputs")
        }
    }
}

function compactErroredToolInputs(
    state: SessionState,
    messages: WithParts[],
    frontierStartIndex: number,
    telemetry: ByteBudgetTelemetry,
): void {
    for (let messageIndex = 0; messageIndex < frontierStartIndex; messageIndex++) {
        const message = messages[messageIndex]
        if (!message) {
            continue
        }

        for (let partIndex = 0; partIndex < message.parts.length; partIndex++) {
            const part = message.parts[partIndex]
            if (part?.type !== "tool" || part.state?.status !== "error") {
                continue
            }

            const toolState = getMutableToolState(part)
            const inputText = stringifyUnknown(toolState.input)
            if (byteLength(inputText) <= TOOL_ERROR_INPUT_COMPACT_THRESHOLD_BYTES) {
                continue
            }

            toolState.input = compactErrorInput(part.tool, toolState.input, stringifyUnknown(toolState.error))
            recordToolMutation(state, telemetry, messages, messageIndex, partIndex, "compactErroredToolInputs")
        }
    }
}

function collapseAssistantFiller(
    state: SessionState,
    messages: WithParts[],
    frontierStartIndex: number,
    telemetry: ByteBudgetTelemetry,
): void {
    for (let messageIndex = 0; messageIndex < frontierStartIndex; messageIndex++) {
        const message = messages[messageIndex]
        if (!message || message.info.role !== "assistant") {
            continue
        }
        if (message.parts.some((part) => part.type === "tool")) {
            continue
        }

        const text = message.parts
            .filter((part): part is TextPart => part.type === "text")
            .map((part) => part.text)
            .join("\n\n")

        if (!text || hasEvidenceDecisionOrRequest(text) || !looksLikeAssistantFiller(text)) {
            continue
        }

        const firstTextPart = message.parts.find((part): part is TextPart => part.type === "text")
        if (!firstTextPart) {
            continue
        }

        firstTextPart.text = buildCollapsedTextMarker("Older assistant filler omitted", text)
        message.parts = [firstTextPart]
        recordMessageMutation(state, telemetry, message, "collapseAssistantFiller")
    }
}

function removeOldNonProtectedMessages(
    state: SessionState,
    messages: WithParts[],
    frontierStartIndex: number,
    effectiveMaxPayloadBytes: number,
    telemetry: ByteBudgetTelemetry,
): void {
    for (let index = 0; index < frontierStartIndex && measureMessagePayloadBytes(messages) > effectiveMaxPayloadBytes; ) {
        const message = messages[index]
        if (!message || isProtectedForRemoval(message)) {
            index++
            continue
        }

        if (message.info.role === "user") {
            index++
            continue
        }

        recordMessageMutation(state, telemetry, message, "removeOldNonProtectedMessages")
        messages.splice(index, 1)
        frontierStartIndex--
    }
}

function createTelemetry(): ByteBudgetTelemetry {
    return {
        reductionPasses: new Set<string>(),
        affectedMessageRefs: new Set<string>(),
        affectedCallIds: new Set<string>(),
    }
}

function summarizeTelemetry(values: Set<string>): string[] {
    return Array.from(values).slice(0, MAX_TELEMETRY_ITEMS)
}

function recordMessageMutation(
    state: SessionState,
    telemetry: ByteBudgetTelemetry,
    message: WithParts,
    passName: string,
): void {
    telemetry.reductionPasses.add(passName)
    telemetry.affectedMessageRefs.add(resolveMessageRef(state, message))
}

function recordTextMutation(
    state: SessionState,
    telemetry: ByteBudgetTelemetry,
    messages: WithParts[],
    messageIndex: number,
    passName: string,
): void {
    const message = messages[messageIndex]
    if (!message) {
        return
    }

    recordMessageMutation(state, telemetry, message, passName)
}

function recordToolMutation(
    state: SessionState,
    telemetry: ByteBudgetTelemetry,
    messages: WithParts[],
    messageIndex: number,
    partIndex: number,
    passName: string,
): void {
    const message = messages[messageIndex]
    const part = getToolPart(messages, messageIndex, partIndex)
    if (!message || !part) {
        return
    }

    recordMessageMutation(state, telemetry, message, passName)
    telemetry.affectedCallIds.add(part.callID)
}

function resolveMessageRef(state: SessionState, message: WithParts): string {
    return state.messageIds.byRawId.get(message.info.id) ?? message.info.id
}

function isProtectedForRemoval(message: WithParts): boolean {
    return message.parts.some((part) => {
        if (part.type === "tool") {
            const toolState = getMutableToolState(part)
            return typeof toolState.output === "string" && toolState.output.includes("[Compressed conversation section]")
        }
        if (part.type === "text") {
            return /\[Compressed conversation section\]|<dcp-message-id>BLOCKED<\/dcp-message-id>|<dcp-message-id>b\d+<\/dcp-message-id>/i.test(
                part.text,
            )
        }
        return false
    })
}

function compactToolOutput(outputText: string): string {
    const bytes = byteLength(outputText)
    const lines = splitNonEmptyLines(outputText)
    const retained = new Set<string>()

    for (const line of lines.slice(0, 2)) {
        retained.add(line)
    }
    for (const line of lines.slice(-2)) {
        retained.add(line)
    }
    for (const line of lines) {
        if (shouldRetainLine(line)) {
            retained.add(line)
        }
    }

    const body = capRetainedBody(Array.from(retained))
    return `[Byte budget compacted tool output | omittedBytes=${bytes} | sha256=${sha256(outputText)}]\n${body}`
}

function compactErrorInput(toolName: string, input: unknown, errorText: string): Record<string, unknown> {
    const inputText = stringifyUnknown(input)
    return {
        tool: toolName,
        keys: isRecord(input) ? Object.keys(input) : [],
        error: truncateOneLine(errorText, 400),
        sha256: sha256(inputText),
        omittedBytes: byteLength(inputText),
    }
}

function shouldRetainLine(line: string): boolean {
    return (
        /https?:\/\//i.test(line) ||
        /\b(PASS|FAIL|ERROR|WARN)\b/.test(line) ||
        /^(?:[AMDRCU?]{1,2}\s+\S+|diff --git|---\s+|\+\+\+\s+|rename\s+(?:from|to)\s+|@@\s)/.test(
            line,
        ) ||
        /(?:^|\s)(?:\.{0,2}\/|\/)[^\s]+/.test(line)
    )
}

function capRetainedBody(lines: string[]): string {
    if (lines.length === 0) {
        return "[no retained lines]"
    }

    const retained: string[] = []
    let totalBytes = 0
    for (const line of lines) {
        const nextBytes = byteLength(retained.length === 0 ? line : `${line}\n`)
        if (totalBytes + nextBytes > RETAINED_OUTPUT_BODY_CAP_BYTES) {
            break
        }
        retained.push(line)
        totalBytes += nextBytes
    }

    return retained.join("\n")
}

function buildErrorPreview(toolName: string, errorText: string): string {
    const lines = splitNonEmptyLines(errorText)
    const retained: string[] = []

    for (const line of lines) {
        if (retained.length >= 6) {
            break
        }
        if (/https?:\/\//i.test(line) || /(?:^|\s)(?:\.{0,2}\/|\/)[^\s]+/.test(line)) {
            retained.push(line)
            continue
        }
        if (/\b(error|failed|exception|timeout|ENOENT|EACCES)\b/i.test(line)) {
            retained.push(line)
        }
    }

    if (retained.length === 0 && lines[0]) {
        retained.push(lines[0])
    }

    return [
        `tool=${toolName}`,
        ...retained,
        `sha256=${sha256(errorText)}`,
    ].join("\n")
}

function looksLikeAssistantFiller(text: string): boolean {
    const normalized = normalizeWhitespace(text).toLowerCase()
    return (
        normalized.startsWith("i'll") ||
        normalized.startsWith("i will") ||
        normalized.startsWith("let me") ||
        normalized.startsWith("sure") ||
        normalized.startsWith("of course") ||
        normalized.includes("completed successfully") ||
        normalized.includes("all dependencies have been installed") ||
        normalized.includes("here's what happened") ||
        normalized.includes("i can help")
    )
}

function hasEvidenceDecisionOrRequest(text: string): boolean {
    return (
        /```|https?:\/\/|\b(?:PASS|FAIL|ERROR|WARN)\b|\b(?:because|decided|decision|requested|requirement|acceptance|constraint)\b/i.test(
            text,
        ) ||
        /(?:^|\s)(?:\.{0,2}\/|\/)[^\s]+/.test(text) ||
        /\.[a-z]{2,5}(?::\d+)?\b/i.test(text)
    )
}

function isScaffoldText(text: string): boolean {
    const normalized = normalizeWhitespace(text).toLowerCase()
    return (
        normalized.startsWith("/") ||
        normalized.includes("system-reminder") ||
        normalized.includes("provide exactly one goal") ||
        normalized.includes("do not ask clarifying questions") ||
        normalized.includes("task not complete without") ||
        normalized.includes("must use")
    )
}

function normalizeScaffoldText(text: string): string {
    return normalizeWhitespace(text)
        .toLowerCase()
        .replace(/m\d+/g, "m")
        .replace(/b\d+/g, "b")
        .replace(/ses[_-][\w-]+/g, "ses")
        .replace(/msg[_-][\w-]+/g, "msg")
        .replace(/call[_-][\w-]+/g, "call")
        .replace(/\d+/g, "#")
}

function normalizeErrorSignature(text: string): string {
    return normalizeWhitespace(text)
        .toLowerCase()
        .replace(/https?:\/\/\S+/g, "url")
        .replace(/(?:^|\s)(?:\.{0,2}\/|\/)[^\s]+/g, " path ")
        .replace(/\d+/g, "#")
}

function buildCollapsedTextMarker(label: string, text: string): string {
    return `[${label} | omittedBytes=${byteLength(text)} | sha256=${sha256(text)}]`
}

function getToolPart(messages: WithParts[], messageIndex: number, partIndex: number): ToolPart | null {
    const part = messages[messageIndex]?.parts[partIndex]
    return part?.type === "tool" ? part : null
}

function getTextPart(messages: WithParts[], messageIndex: number, partIndex: number): TextPart | null {
    const part = messages[messageIndex]?.parts[partIndex]
    return part?.type === "text" ? part : null
}

function stringifyUnknown(value: unknown): string {
    if (typeof value === "string") {
        return value
    }
    if (value === undefined) {
        return ""
    }
    try {
        return JSON.stringify(value)
    } catch {
        return String(value)
    }
}

function splitNonEmptyLines(text: string): string[] {
    return text
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean)
}

function normalizeWhitespace(text: string): string {
    return text.replace(/\s+/g, " ").trim()
}

function truncateOneLine(text: string, maxChars: number): string {
    const line = normalizeWhitespace(text)
    return line.length <= maxChars ? line : `${line.slice(0, maxChars - 3)}...`
}

function sha256(text: string): string {
    return createHash("sha256").update(text).digest("hex")
}

function byteLength(text: string): number {
    return Buffer.byteLength(text, "utf8")
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return !!value && typeof value === "object" && !Array.isArray(value)
}

function getMutableToolState(part: ToolPart): MutableToolState {
    return part.state as MutableToolState
}

export const BYTE_BUDGET_DEFAULTS = {
    hardLimitBytes: DEFAULT_HARD_LIMIT_BYTES,
    reserveBytes: DEFAULT_RESERVE_BYTES,
    safetyBytes: DEFAULT_SAFETY_BYTES,
    safeClampTargetBytes: SAFE_CLAMP_TARGET_BYTES,
}

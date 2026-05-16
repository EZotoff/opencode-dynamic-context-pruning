import assert from "node:assert/strict"
import test from "node:test"
import { getInvalidConfigKeys, validateConfigTypes } from "../lib/config"
import {
    allocateBlockId,
    allocateRunId,
    applyCompressionState,
    wrapCompressedSummary,
} from "../lib/compress/state"
import { normalizeBoundedRangeSummary } from "../lib/compress/range-utils"
import { getRecompressibleCompressionTargets } from "../lib/commands/compression-targets"
import {
    BYTE_BUDGET_DEFAULTS,
    measureMessagePayloadBytes,
    pruneByByteBudget,
} from "../lib/messages/byte-budget"
import { prune } from "../lib/messages/prune"
import { syncCompressionBlocks } from "../lib/messages/sync"
import { countTokens } from "../lib/token-utils"
import { createSessionState, type WithParts } from "../lib/state"

const sessionID = "ses_byte_budget"

function createLogger() {
    const warnings: string[] = []
    const infos: string[] = []

    return {
        warnings,
        infos,
        logger: {
            warn(message: string) {
                warnings.push(message)
            },
            info(message: string) {
                infos.push(message)
            },
            debug() {},
            error() {},
        },
    }
}

function textPart(messageID: string, id: string, text: string) {
    return {
        id,
        messageID,
        sessionID,
        type: "text" as const,
        text,
    }
}

function toolPartCompleted(messageID: string, callID: string, tool: string, output: unknown, input?: unknown) {
    return {
        id: `${callID}-part`,
        messageID,
        sessionID,
        type: "tool" as const,
        tool,
        callID,
        state: {
            status: "completed" as const,
            input: input ?? { note: tool },
            output,
        },
    }
}

function toolPartError(messageID: string, callID: string, tool: string, error: string, input: unknown) {
    return {
        id: `${callID}-part`,
        messageID,
        sessionID,
        type: "tool" as const,
        tool,
        callID,
        state: {
            status: "error" as const,
            input,
            error,
        },
    }
}

function buildMessage(
    id: string,
    role: "user" | "assistant",
    created: number,
    parts: WithParts["parts"],
): WithParts {
    const info =
        role === "user"
            ? {
                  id,
                  role,
                  sessionID,
                  agent: "assistant",
                  model: {
                      providerID: "anthropic",
                      modelID: "claude-test",
                  },
                  time: { created },
              }
            : {
                  id,
                  role,
                  sessionID,
                  agent: "assistant",
                  time: { created },
              }

    return {
        info: info as WithParts["info"],
        parts,
    }
}

function buildConfig() {
    return {
        compress: {
            mode: "range",
            maxPayloadBytes: null,
        },
    } as any
}

function buildHugeToolOutput(index: number): string {
    const importantLines = [
        `PASS case-${index}`,
        `WARN stale-output-${index}`,
        `/tmp/project-${index}/src/file-${index}.ts`,
        `https://example.com/logs/${index}`,
        `M src/changed-${index}.ts`,
    ].join("\n")
    const bulk = `line-${index}-payload `.repeat(12_000)
    return `${importantLines}\n${bulk}\nFAIL case-${index}`
}

function assignRefs(state: ReturnType<typeof createSessionState>, messages: WithParts[]) {
    let nextRef = 1
    for (const message of messages) {
        const ref = `m${String(nextRef).padStart(4, "0")}`
        state.messageIds.byRawId.set(message.info.id, ref)
        state.messageIds.byRef.set(ref, message.info.id)
        nextRef++
    }
    state.messageIds.nextRef = nextRef
}

test("bounded range import keeps normalized archive summaries and archived coverage", () => {
    const state = createSessionState()
    const rawMessageIds = ["msg-1", "msg-2", "msg-3", "msg-4"]
    const longSummary = `${"Bounded range summaries should stay concise while preserving critical findings. ".repeat(
        500,
    )} (b1) {block_2}`
    const normalizedSummary = normalizeBoundedRangeSummary(longSummary, 1200)
    const wrappedSummary = wrapCompressedSummary(1, normalizedSummary)
    const blockId = allocateBlockId(state)
    const runId = allocateRunId(state)

    applyCompressionState(
        state,
        {
            topic: "bounded-source-import",
            batchTopic: "bounded-source-import",
            startId: "m0001",
            endId: "m0004",
            mode: "range",
            runId,
            compressMessageId: "msg-compress",
            compressCallId: "call-compress",
            summaryTokens: countTokens(wrappedSummary),
            retentionMode: "bounded",
        },
        {
            startReference: { kind: "message", rawIndex: 0, messageId: rawMessageIds[0] },
            endReference: { kind: "message", rawIndex: 3, messageId: rawMessageIds[3] },
            messageIds: rawMessageIds,
            messageTokenById: new Map(rawMessageIds.map((messageId) => [messageId, 100])),
            toolIds: [],
            requiredBlockIds: [],
        },
        rawMessageIds[0],
        blockId,
        wrappedSummary,
        [],
    )

    const messages = rawMessageIds.map((id, index) =>
        buildMessage(id, index === 0 ? "user" : "assistant", index + 1, [textPart(id, `${id}-text`, id)]),
    )

    syncCompressionBlocks(state, createLogger().logger as any, messages)

    const block = state.prune.messages.blocksById.get(blockId)
    assert.equal(block?.retentionMode, "bounded")
    assert.equal(block?.archiveRawMessages, true)
    assert.match(normalizedSummary, /Older archived detail omitted\./)
    assert.ok(countTokens(normalizedSummary) <= 1200)
    assert.doesNotMatch(normalizedSummary, /\(b\d+\)|\{block_\d+\}/)

    for (const messageId of rawMessageIds) {
        const entry = state.prune.messages.byMessageId.get(messageId)
        assert.ok(entry)
        assert.ok(entry?.archivedBlockIds.includes(blockId))
        assert.ok(entry?.activeBlockIds.includes(blockId))
    }

    const targets = getRecompressibleCompressionTargets(
        state.prune.messages,
        new Set(["msg-compress", ...rawMessageIds]),
    )
    assert.equal(targets.length, 0)

    const pruneState = createSessionState()
    pruneState.prune.messages.byMessageId.set("msg-archived", {
        tokenCount: 10,
        allBlockIds: [1],
        activeBlockIds: [],
        archivedBlockIds: [1],
    })
    pruneState.prune.messages.byMessageId.set("msg-keep", {
        tokenCount: 10,
        allBlockIds: [],
        activeBlockIds: [],
        archivedBlockIds: [],
    })
    const prunedMessages = [
        buildMessage("msg-archived", "assistant", 1, [textPart("msg-archived", "archived", "old")]),
        buildMessage("msg-keep", "assistant", 2, [textPart("msg-keep", "keep", "new")]),
    ]
    prune(pruneState, createLogger().logger as any, buildConfig(), prunedMessages)
    assert.deepEqual(
        prunedMessages.map((message) => message.info.id),
        ["msg-keep"],
    )
})

test("maxPayloadBytes config key is recognized and validated", () => {
    const invalidKeys = getInvalidConfigKeys({
        compress: {
            maxPayloadBytes: 1_802_240,
        },
    })
    assert.deepEqual(invalidKeys, [])

    const validErrors = validateConfigTypes({
        compress: {
            maxPayloadBytes: 1_802_240,
        },
    })
    assert.equal(validErrors.length, 0)

    const invalidErrors = validateConfigTypes({
        compress: {
            maxPayloadBytes: 4_096,
        },
    })
    assert.match(
        invalidErrors.map((error) => `${error.key}:${error.expected}`).join("\n"),
        /compress\.maxPayloadBytes:integer >= 65536/,
    )
})

test("byte budget compacts old content below the safe clamp target", () => {
    const state = createSessionState()
    const { logger } = createLogger()
    const repeatedScaffold = `${"/review-work Follow the protocol exactly. ".repeat(40)}\nPROVIDE EXACTLY ONE GOAL.`
    const todoSnapshot = JSON.stringify(
        {
            todos: Array.from({ length: 60 }, (_, index) => ({
                content: `todo-${index}`,
                status: index === 59 ? "in_progress" : "completed",
            })),
        },
        null,
        2,
    )
    const hugeErroredInput = {
        filePath: "/tmp/project/huge.log",
        payload: "E".repeat(80_000),
        extra: "diagnostic".repeat(2_000),
    }

    const messages: WithParts[] = [
        buildMessage("msg-scaffold-1", "assistant", 1, [textPart("msg-scaffold-1", "s1", repeatedScaffold)]),
        buildMessage("msg-scaffold-2", "assistant", 2, [textPart("msg-scaffold-2", "s2", repeatedScaffold)]),
        buildMessage("msg-todo-1", "assistant", 3, [toolPartCompleted("msg-todo-1", "call-todo-1", "todowrite", todoSnapshot)]),
        buildMessage("msg-todo-2", "assistant", 4, [toolPartCompleted("msg-todo-2", "call-todo-2", "todowrite", todoSnapshot)]),
        buildMessage("msg-error-1", "assistant", 5, [
            toolPartError(
                "msg-error-1",
                "call-error-1",
                "bash",
                "ERROR timeout while fetching https://example.com/api from /tmp/project/huge.log",
                hugeErroredInput,
            ),
        ]),
        buildMessage("msg-error-2", "assistant", 6, [
            toolPartError(
                "msg-error-2",
                "call-error-2",
                "bash",
                "ERROR timeout while fetching https://example.com/api from /tmp/project/huge.log",
                hugeErroredInput,
            ),
        ]),
        ...Array.from({ length: 14 }, (_, index) =>
            buildMessage(`msg-tool-${index + 1}`, "assistant", 10 + index, [
                toolPartCompleted(
                    `msg-tool-${index + 1}`,
                    `call-tool-${index + 1}`,
                    "bash",
                    buildHugeToolOutput(index + 1),
                    { command: `npm test suite-${index + 1}` },
                ),
            ]),
        ),
        buildMessage("msg-frontier-user", "user", 100, [
            textPart("msg-frontier-user", "frontier-user", "Please keep this active frontier request intact."),
        ]),
        buildMessage("msg-frontier-assistant", "assistant", 101, [
            textPart("msg-frontier-assistant", "frontier-assistant", "Active frontier acknowledgement."),
        ]),
    ]

    assignRefs(state, messages)
    const startingBytes = measureMessagePayloadBytes(messages)
    const result = pruneByByteBudget(state, logger as any, messages, {
        maxPayloadBytes: 3_000_000,
    })

    console.log(`fixture-byte-count-start=${startingBytes}`)
    console.log(`fixture-byte-count-end=${result.endingBytes}`)

    assert.ok(startingBytes > BYTE_BUDGET_DEFAULTS.hardLimitBytes)
    assert.ok(result.endingBytes <= BYTE_BUDGET_DEFAULTS.safeClampTargetBytes)
    assert.equal(result.effectiveMaxPayloadBytes, BYTE_BUDGET_DEFAULTS.safeClampTargetBytes)
    assert.ok(messages.some((message) => message.info.id === "msg-frontier-user"))
    assert.ok(messages.some((message) => message.info.id === "msg-frontier-assistant"))

    const collapsedScaffold = messages.find((message) => message.info.id === "msg-scaffold-1")?.parts[0]
    assert.equal(collapsedScaffold?.type, "text")
    assert.match((collapsedScaffold as any).text, /Older repeated scaffold omitted/)

    const compactedTodo = messages.find((message) => message.info.id === "msg-todo-1")?.parts[0]
    assert.equal(compactedTodo?.type, "tool")
    assert.match(String((compactedTodo as any).state.output), /Older todo snapshot omitted/)

    const compactedError = messages.find((message) => message.info.id === "msg-error-1")?.parts[0]
    assert.equal(compactedError?.type, "tool")
    assert.equal(typeof (compactedError as any).state.input, "object")
    assert.match(String((compactedError as any).state.error), /Repeated error loop omitted/)

    const compactedTool = messages.find((message) => message.info.id === "msg-tool-1")?.parts[0]
    assert.equal(compactedTool?.type, "tool")
    assert.match(String((compactedTool as any).state.output), /Byte budget compacted tool output/)
})

test("byte budget fails closed when the protected frontier alone exceeds the budget", () => {
    const state = createSessionState()
    const { warnings, logger } = createLogger()
    const largeFrontierText = "frontier ".repeat(260_000)
    const messages: WithParts[] = [
        buildMessage("msg-frontier-user-only", "user", 1, [
            textPart("msg-frontier-user-only", "frontier-only", largeFrontierText),
        ]),
    ]

    const beforeBytes = measureMessagePayloadBytes(messages)
    const result = pruneByByteBudget(state, logger as any, messages, {
        maxPayloadBytes: BYTE_BUDGET_DEFAULTS.safeClampTargetBytes,
    })

    console.log(warnings[0])

    assert.equal(result.startingBytes, beforeBytes)
    assert.equal(result.endingBytes, beforeBytes)
    assert.match(result.diagnostics.join("\n"), /protected frontier exceeds maxPayloadBytes/)
    assert.match(warnings.join("\n"), /protected frontier exceeds maxPayloadBytes/)
})

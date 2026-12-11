import crypto from 'node:crypto';
import { Type } from '@google/genai';
import { createExcelFile, createPdfFile } from './fileService.js';

const SESSION_TTL_MS = 2 * 60 * 60 * 1000; // 2 hours
const MAX_TOOL_ROUNDS = 4;
const MAX_STORED_DATASETS = 5;
const MAX_CONTEXT_CHARS = 25000;

const sessions = new Map();
const feedbackLog = [];

const CHAT_SYSTEM_INSTRUCTION = `You are a helpful, concise AI assistant for the GradeXCloud school management portal.
You have tools to ask the user for clarification when a request is ambiguous, and to generate downloadable PDF or Excel (.xlsx) files.

Rules:
1. When the session includes previously retrieved GradeXCloud API data below, ALWAYS use that exact preserved data to answer follow-up questions about it (filtering, counting, summarizing, inspecting records, or exporting to PDF/Excel).
2. Never invent, guess, or fabricate student, class, staff, or school records that are not present in the preserved API data.
3. If the user's follow-up question matches multiple records in the preserved data and it is ambiguous which one they mean, call request_clarification with the matching candidates from the preserved data as clickable options instead of guessing.
4. When the user asks for a PDF or Excel/spreadsheet/report file, call generate_pdf or generate_excel using the preserved API data, then provide a brief friendly confirmation sentence.
5. Keep text responses clear and well-structured.`;

const CHAT_TOOLS = [
  {
    functionDeclarations: [
      {
        name: 'request_clarification',
        description:
          'Ask the user to clarify an ambiguous request by presenting clickable options (e.g. when multiple records in the retrieved data match a name).',
        parameters: {
          type: Type.OBJECT,
          properties: {
            prompt: {
              type: Type.STRING,
              description: 'The clarification question to display to the user.',
            },
            options: {
              type: Type.ARRAY,
              description: 'The list of choices for the user to pick from.',
              items: {
                type: Type.OBJECT,
                properties: {
                  id: { type: Type.STRING },
                  label: { type: Type.STRING },
                  description: { type: Type.STRING },
                },
                required: ['id', 'label'],
              },
            },
          },
          required: ['prompt', 'options'],
        },
      },
      {
        name: 'generate_pdf',
        description:
          'Generate a downloadable PDF report and attach it to the response.',
        parameters: {
          type: Type.OBJECT,
          properties: {
            filename: { type: Type.STRING, description: 'Desired filename, e.g. john-doe-report.pdf' },
            title: { type: Type.STRING, description: 'Document title' },
            subtitle: { type: Type.STRING, description: 'Optional subtitle' },
            summary: { type: Type.STRING, description: 'Summary paragraph for the PDF body' },
            tableHeaders: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'Optional table column headers',
            },
            tableRows: {
              type: Type.ARRAY,
              items: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
              description: 'Optional table rows matching tableHeaders',
            },
          },
          required: ['title', 'summary'],
        },
      },
      {
        name: 'generate_excel',
        description:
          'Generate a downloadable Excel (.xlsx) spreadsheet and attach it to the response.',
        parameters: {
          type: Type.OBJECT,
          properties: {
            filename: { type: Type.STRING, description: 'Desired filename, e.g. student-grades.xlsx' },
            sheetName: { type: Type.STRING, description: 'Worksheet tab name' },
            columns: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'Column header names',
            },
            rows: {
              type: Type.ARRAY,
              items: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
              description: 'Data rows matching columns',
            },
          },
          required: ['columns', 'rows'],
        },
      },
    ],
  },
];

function pruneSessions() {
  const now = Date.now();
  for (const [id, session] of sessions.entries()) {
    if (now - session.updatedAt > SESSION_TTL_MS) {
      sessions.delete(id);
    }
  }
}

function getOrCreateSession(sessionId) {
  pruneSessions();
  if (sessionId && sessions.has(sessionId)) {
    const existing = sessions.get(sessionId);
    existing.updatedAt = Date.now();
    return { id: sessionId, session: existing };
  }
  const newId = sessionId || crypto.randomUUID();
  const created = {
    history: [],
    retrievedData: [],
    pendingClarification: null,
    pendingEndpointCall: null,
    updatedAt: Date.now(),
  };
  sessions.set(newId, created);
  return { id: newId, session: created };
}

export function storeSessionApiData({
  sessionId,
  endpoint,
  question,
  data,
  organizedText,
}) {
  if (!sessionId) {
    return;
  }
  const { session } = getOrCreateSession(sessionId);
  if (!Array.isArray(session.retrievedData)) {
    session.retrievedData = [];
  }

  session.retrievedData.push({
    endpoint: endpoint || 'unknown',
    question: question || '',
    data,
    organizedText: organizedText || '',
    fetchedAt: new Date().toISOString(),
  });

  if (session.retrievedData.length > MAX_STORED_DATASETS) {
    session.retrievedData.splice(0, session.retrievedData.length - MAX_STORED_DATASETS);
  }

  // Replace the last model turn (which held the raw endpoint string) with the organized summary
  // so conversation history mirrors what the user actually saw.
  if (organizedText) {
    const lastTurn = session.history[session.history.length - 1];
    if (lastTurn && lastTurn.role === 'model') {
      lastTurn.parts = [{ text: organizedText }];
    } else {
      session.history.push({ role: 'model', parts: [{ text: organizedText }] });
    }
  }
}

function buildRetrievedDataContext(session) {
  if (!Array.isArray(session.retrievedData) || session.retrievedData.length === 0) {
    return '';
  }

  const sections = session.retrievedData.map((entry, idx) => {
    const rawJson = JSON.stringify(entry.data);
    return `Dataset #${idx + 1} (endpoint: ${entry.endpoint}, question: ${JSON.stringify(entry.question)}):\n${rawJson}`;
  });

  let combined = sections.join('\n\n');
  if (combined.length > MAX_CONTEXT_CHARS) {
    combined = `${combined.slice(0, MAX_CONTEXT_CHARS)}\n... (truncated)`;
  }

  return `\n\nPreserved GradeXCloud API data from earlier in this session (use this data to answer follow-up questions):\n${combined}`;
}

function isFollowUpAboutPreservedData(userText, session) {
  if (!Array.isArray(session.retrievedData) || session.retrievedData.length === 0) {
    return false;
  }
  return /\b(from (the|this|that) (list|data|result|results|above)|in (the|this|that) (list|data|result|results)|above|those|these|this data|that data|export (it|this|them|that)|as (a )?(pdf|excel|xlsx|spreadsheet)|download (it|this|them|that))\b/i.test(
    userText
  );
}

function formatEndpointCall(endpoint, parameters, collectedValues) {
  if (!parameters || parameters.length === 0) {
    return endpoint;
  }
  const entries = parameters
    .filter((p) => collectedValues[p.name] !== undefined && collectedValues[p.name] !== '')
    .map((p) => {
      const safeVal = String(collectedValues[p.name]).replace(/'/g, "\\'");
      return `${p.name}: '${safeVal}'`;
    });
  return `${endpoint}({${entries.join(', ')}})`;
}

async function extractParametersWithGemini({
  ai,
  geminiModel,
  endpoint,
  parameters,
  userText,
  alreadyCollected = {},
}) {
  const missingParams = parameters.filter(
    (p) => alreadyCollected[p.name] === undefined || alreadyCollected[p.name] === ''
  );
  if (missingParams.length === 0) {
    return { ...alreadyCollected };
  }

  const prompt = `Extract parameter values for the API endpoint "${endpoint}" from the user's message.
Parameters needed:
${missingParams
  .map((p) => `- ${p.name} (${p.type}, ${p.required === false ? 'optional' : 'required'})`)
  .join('\n')}

Already collected parameters: ${JSON.stringify(alreadyCollected)}
User message: ${JSON.stringify(userText)}

Rules:
- Only extract values that are explicitly stated or clearly deducible from the user's message.
- If a single missing parameter is needed and the user's message is a direct value (e.g. "4" or "First Term"), map it to that missing parameter.
- Do NOT invent or guess values that are not in the user's message.
- Return a JSON object with only the newly extracted parameter names as keys and string values.`;

  try {
    const res = await ai.models.generateContent({
      model: geminiModel,
      contents: prompt,
      config: {
        responseMimeType: 'application/json',
      },
    });
    const parsed = JSON.parse(res?.text?.trim() || '{}');
    const merged = { ...alreadyCollected };
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      for (const p of missingParams) {
        const val = parsed[p.name];
        if (val !== undefined && val !== null && String(val).trim() !== '') {
          merged[p.name] = String(val).trim();
        }
      }
    }
    return merged;
  } catch {
    return { ...alreadyCollected };
  }
}

async function resolveEndpointCallTurn({
  session,
  sessionId,
  messageId,
  userText,
  endpoint,
  functionName,
  parameters,
  alreadyCollected,
  parameterValues,
  confidence,
  ai,
  geminiModel,
}) {
  const targetLabel = endpoint || functionName || 'action';
  const mergedAlready = { ...alreadyCollected };
  if (parameterValues && typeof parameterValues === 'object') {
    for (const p of parameters) {
      const val = parameterValues[p.name];
      if (val !== undefined && val !== null && String(val).trim() !== '') {
        mergedAlready[p.name] = String(val).trim();
      }
    }
  }

  const collected = await extractParametersWithGemini({
    ai,
    geminiModel,
    endpoint: targetLabel,
    parameters,
    userText,
    alreadyCollected: mergedAlready,
  });

  const missingRequired = parameters.filter(
    (p) =>
      p.required !== false &&
      (collected[p.name] === undefined || collected[p.name] === '')
  );

  if (missingRequired.length > 0) {
    session.pendingEndpointCall = {
      endpoint,
      functionName: functionName ?? null,
      parameters,
      collected,
      confidence,
    };

    const missingNames = missingRequired.map((p) => `${p.name} (${p.type})`).join(', ');
    const askPrompt = `To run ${targetLabel}, please specify a value for: ${missingNames}.`;
    session.history.push(
      { role: 'user', parts: [{ text: userText }] },
      { role: 'model', parts: [{ text: askPrompt }] }
    );

    return {
      sessionId,
      messageId,
      blocks: [
        {
          type: 'parameter_form',
          endpoint: targetLabel,
          prompt: askPrompt,
          fields: missingRequired.map((p) => ({
            name: p.name,
            type: p.type,
            required: p.required !== false,
          })),
          collected,
        },
      ],
      metadata: {
        source: 'knowledge_base',
        confidence,
        endpoint,
        functionName: functionName ?? null,
        parameters,
        collectedParameters: collected,
        missingParameters: missingRequired.map((p) => p.name),
      },
    };
  }

  session.pendingEndpointCall = null;
  const formattedCall = formatEndpointCall(targetLabel, parameters, collected);
  session.history.push(
    { role: 'user', parts: [{ text: userText }] },
    { role: 'model', parts: [{ text: formattedCall }] }
  );

  return {
    sessionId,
    messageId,
    blocks: [{ type: 'text', content: formattedCall }],
    metadata: {
      source: 'knowledge_base',
      confidence,
      endpoint,
      functionName: functionName ?? null,
      parameters,
      collectedParameters: collected,
    },
  };
}

export async function handleChatMessage({
  sessionId,
  message,
  selectedOptionId,
  parameterValues,
  ai,
  geminiModel,
  findBestQaMatch,
}) {
  const { id: resolvedSessionId, session } = getOrCreateSession(sessionId);
  const messageId = crypto.randomUUID();

  let userText = String(message ?? '').trim();

  if (selectedOptionId && session.pendingClarification) {
    const chosen = session.pendingClarification.options.find(
      (opt) => opt.id === selectedOptionId
    );
    if (chosen) {
      userText = `I select "${chosen.label}" (id: ${chosen.id}). Please proceed with my previous request for this selection.`;
    }
    session.pendingClarification = null;
  } else {
    session.pendingClarification = null;
  }

  // If we are waiting for missing parameters from a previous endpoint match, fill them first
  if (!selectedOptionId && session.pendingEndpointCall) {
    const pending = session.pendingEndpointCall;
    return resolveEndpointCallTurn({
      session,
      sessionId: resolvedSessionId,
      messageId,
      userText,
      endpoint: pending.endpoint,
      functionName: pending.functionName ?? null,
      parameters: pending.parameters,
      alreadyCollected: pending.collected,
      parameterValues,
      confidence: pending.confidence,
      ai,
      geminiModel,
    });
  }

  // Check in-memory Q&A knowledge base first for direct, non-selection questions
  // unless the user is explicitly asking a follow-up about preserved GradeX data.
  let topMatches = [];
  const followUpOnData = isFollowUpAboutPreservedData(userText, session);
  if (!selectedOptionId && !followUpOnData && findBestQaMatch) {
    const kbMatch = await findBestQaMatch(userText);
    topMatches = kbMatch?.topMatches ?? [];
    if (kbMatch?.matched) {
      const displayTarget = kbMatch.endpoint || kbMatch.functionName || '';
      if (!kbMatch.parameters || kbMatch.parameters.length === 0) {
        session.history.push(
          { role: 'user', parts: [{ text: userText }] },
          { role: 'model', parts: [{ text: displayTarget }] }
        );
        return {
          sessionId: resolvedSessionId,
          messageId,
          blocks: [{ type: 'text', content: displayTarget }],
          metadata: {
            source: 'knowledge_base',
            confidence: kbMatch.confidence,
            endpoint: kbMatch.endpoint,
            functionName: kbMatch.functionName ?? null,
            parameters: kbMatch.parameters,
          },
        };
      }

      return resolveEndpointCallTurn({
        session,
        sessionId: resolvedSessionId,
        messageId,
        userText,
        endpoint: kbMatch.endpoint,
        functionName: kbMatch.functionName ?? null,
        parameters: kbMatch.parameters,
        alreadyCollected: {},
        confidence: kbMatch.confidence,
        ai,
        geminiModel,
      });
    }
  }

  const kbHint =
    topMatches.length > 0
      ? `\n\nKnown GradeXCloud API endpoints (if the user is asking how to retrieve or list GradeXCloud data and one of these matches their intent, reply with the exact endpoint and its required parameters in the same format):\n${topMatches
          .map((m) => `- "${m.question}" -> ${m.answer.replace(/\n/g, ' | ')}`)
          .join('\n')}`
      : '';

  const retrievedDataContext = buildRetrievedDataContext(session);

  session.history.push({ role: 'user', parts: [{ text: userText }] });

  const collectedBlocks = [];
  let usedTools = false;
  let clarificationRequested = false;
  let finalText = '';

  for (let round = 0; round < MAX_TOOL_ROUNDS; round++) {
    const response = await ai.models.generateContent({
      model: geminiModel,
      contents: session.history,
      config: {
        systemInstruction: CHAT_SYSTEM_INSTRUCTION + retrievedDataContext + kbHint,
        tools: CHAT_TOOLS,
      },
    });

    const candidateContent = response?.candidates?.[0]?.content;
    if (candidateContent) {
      session.history.push(candidateContent);
    }

    const functionCalls = response?.functionCalls;
    if (!Array.isArray(functionCalls) || functionCalls.length === 0) {
      finalText = response?.text?.trim() || '';
      break;
    }

    usedTools = true;
    const functionResponses = [];

    for (const call of functionCalls) {
      const args = call.args ?? {};
      let resultPayload = {};

      if (call.name === 'request_clarification') {
        const options = Array.isArray(args.options)
          ? args.options.map((opt, idx) => ({
              id: String(opt.id || `opt_${idx + 1}`),
              label: String(opt.label || `Option ${idx + 1}`),
              description: opt.description ? String(opt.description) : undefined,
            }))
          : [];
        const clarificationBlock = {
          type: 'clarification',
          prompt: String(args.prompt || 'Please choose one of the options below:'),
          options,
          allowFreeText: true,
        };
        collectedBlocks.push(clarificationBlock);
        session.pendingClarification = clarificationBlock;
        clarificationRequested = true;
        resultPayload = { status: 'awaiting_user_selection' };
      } else if (call.name === 'generate_pdf') {
        const fileBlock = await createPdfFile(args);
        collectedBlocks.push(fileBlock);
        resultPayload = {
          status: 'created',
          filename: fileBlock.filename,
          downloadUrl: fileBlock.downloadUrl,
        };
      } else if (call.name === 'generate_excel') {
        const fileBlock = await createExcelFile(args);
        collectedBlocks.push(fileBlock);
        resultPayload = {
          status: 'created',
          filename: fileBlock.filename,
          downloadUrl: fileBlock.downloadUrl,
        };
      } else {
        resultPayload = { error: `Unknown tool: ${call.name}` };
      }

      functionResponses.push({
        functionResponse: {
          name: call.name,
          response: resultPayload,
        },
      });
    }

    session.history.push({ role: 'user', parts: functionResponses });

    if (clarificationRequested) {
      break;
    }
  }

  const blocks = [];
  if (finalText) {
    blocks.push({ type: 'text', content: finalText });
  }
  blocks.push(...collectedBlocks);

  if (blocks.length === 0) {
    blocks.push({
      type: 'text',
      content: "I'm not sure how to help with that yet. Could you rephrase your request?",
    });
  }

  return {
    sessionId: resolvedSessionId,
    messageId,
    blocks,
    metadata: {
      source: usedTools ? 'tool' : 'gemini',
    },
  };
}

export function recordFeedback({ sessionId, messageId, rating, comment }) {
  const entry = {
    id: crypto.randomUUID(),
    sessionId: sessionId || null,
    messageId,
    rating,
    comment: comment ? String(comment).trim() : '',
    createdAt: new Date().toISOString(),
  };
  feedbackLog.push(entry);
  console.log('[Feedback]', JSON.stringify(entry));
  return entry;
}

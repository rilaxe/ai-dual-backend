import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import { GoogleGenAI } from '@google/genai';
import Groq from 'groq-sdk';
import similarity from 'compute-cosine-similarity';
import {
  handleChatMessage,
  recordFeedback,
  storeSessionApiData,
} from './services/chatService.js';
import { getStoredFile } from './services/fileService.js';

// ---------------------------------------------------------------------------
// Configuration & Constants
// ---------------------------------------------------------------------------
const PORT = Number(process.env.PORT) || 3000;
const EMBEDDING_MODEL = 'gemini-embedding-001';
const GEMINI_MODEL = 'gemini-3.5-flash-lite';
const GROQ_MODEL = 'qwen/qwen3.8-27b';
const CONFIDENCE_THRESHOLD = 0.72;
const EMBEDDING_BATCH_SIZE = 100;
const FALLBACK_ANSWER =
  "I'm not completely sure about that. Could you rephrase your question?";

const TEXT_ARRANGER_SYSTEM_PROMPT = `You are a fast, lightweight backend formatting utility. Your sole job is to translate unpredictable, raw JSON payloads into a single, casual, and highly natural conversational sentence for a human end-user.

CRITICAL RULES:
1. OUTPUT ONLY THE TEXT: Return only the final conversational sentence. Do not include introductory text, conversational filler, markdown formatting, quotes, or code blocks.
2. INFER MEANING: Analyze the JSON keys and values. Use context clues to guess what they mean (e.g., convert "temp_c: 34" to "a hot 34 degrees", or "avg: 95" to "an awesome average score of 95").
3. DO NOT BLUNDER ON AMBIGUOUS KEYS: If a key is completely unidentifiable or anonymous (like "attr_x: 4"), seamlessly incorporate it without mentioning technical concepts (e.g., "The x value is 4"). 
4. NO JSON JARGON: Never use terms like "JSON", "key", "value", "object", "array", or "string" in your output. Talk about the concepts, not the code structure.
5. KEEP IT SHORT: Restrict the output to a single concise sentence. Avoid long paragraphs or list layouts.`;

// ---------------------------------------------------------------------------
// Custom Error Helper
// ---------------------------------------------------------------------------
class AppError extends Error {
  constructor(message, statusCode = 500) {
    super(message);
    this.statusCode = statusCode;
  }
}

// ---------------------------------------------------------------------------
// AI Clients (Lazy-validated so missing keys surface cleanly)
// ---------------------------------------------------------------------------
function getGeminiClient() {
  if (!process.env.GEMINI_API_KEY) {
    throw new AppError('Missing GEMINI_API_KEY environment variable.', 500);
  }
  return new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
}

function getGroqClient() {
  if (!process.env.GROQ_API_KEY) {
    throw new AppError('Missing GROQ_API_KEY environment variable.', 500);
  }
  return new Groq({ apiKey: process.env.GROQ_API_KEY });
}

// ---------------------------------------------------------------------------
// In-Memory Q&A Knowledge Base (Supports up to 1,000+ entries)
// ---------------------------------------------------------------------------
function formatEndpointAnswer(endpoint, parameters = []) {
  if (!parameters || parameters.length === 0) {
    return `${endpoint}\nParameters: None`;
  }
  const paramList = parameters
    .map((p) => `${p.name} (${p.type}${p.required === false ? ', optional' : ''})`)
    .join(', ');
  return `${endpoint}\nParameters: ${paramList}`;
}

function kbEntry(question, endpoint, parametersOrFn = [], functionNameOrParams = null) {
  let parameters = [];
  let functionName = null;

  if (typeof parametersOrFn === 'string') {
    functionName = parametersOrFn;
    parameters = Array.isArray(functionNameOrParams) ? functionNameOrParams : [];
  } else {
    parameters = Array.isArray(parametersOrFn) ? parametersOrFn : [];
    functionName = typeof functionNameOrParams === 'string' ? functionNameOrParams : null;
  }

  return {
    question,
    endpoint,
    functionName,
    parameters,
    answer: formatEndpointAnswer(endpoint, parameters),
    embedding: null,
  };
}

const qaKnowledgeBase = [
  // Schools & Setup
  kbEntry('List all schools or get all schools in the system', 'school/ListSchools'),
  kbEntry('Get school details and information by school ID', 'school/GetSchoolById', [
    { name: 'id', type: 'string', required: true },
  ]),
  kbEntry('Get current school profile and configuration data', 'school/GetSchoolData'),
  kbEntry('Get all school levels', 'school/GetSchoolLevel'),
  kbEntry('Get all academic sessions', 'school/GetSession'),
  kbEntry('Get the current active academic session and term', 'school/GetCurrentSession'),

  // Classes & Levels
  kbEntry('Get all active school classes', 'school/GetSchoolClasses'),
  kbEntry('Get list of class names', 'school/GetClassNames'),
  kbEntry('Get class details by class ID', 'school/GetClassObject', [
    { name: 'id', type: 'string', required: true },
  ]),
  kbEntry('Get all class levels', 'school/GetClassLevels'),
  kbEntry('Get classes belonging to a specific class level', 'school/GetClassByLevel', [
    { name: 'currentClassLevelId', type: 'string', required: true },
  ]),
  kbEntry('Get the form teacher assigned to a class', 'school/GetFormTeacher', [
    { name: 'currentClassId', type: 'string', required: true },
  ]),

  // Students & Counts
  kbEntry('Get all students in the school', 'school/GetAllStudents'),
  kbEntry('Get paginated list of active students', 'school/GetActiveStudents', [
    { name: 'pgi', type: 'string', required: true },
    { name: 'size', type: 'string', required: true },
  ]),
  kbEntry('Get total number of active students in the school', 'school/GetActiveStudentsCount'),
  kbEntry('Get list of deactivated students', 'school/GetDeactivatedStudents'),
  kbEntry('Get list of all graduated students', 'school/GetAllGraduatedStudent'),
  kbEntry('Get the students list in a class', 'school/GetStudents', [
    { name: 'currentClass', type: 'string', required: true },
  ]),
  kbEntry('Get students enrolled in a class by class ID', 'school/GetStudentByClass', [
    { name: 'classId', type: 'string', required: true },
  ]),
  kbEntry('Get students in a class for a specific session and term', 'school/GetStudentsBySession', [
    { name: 'classId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
  ]),
  kbEntry('Get students in a specific class level', 'school/GetStudentsByLevel', [
    { name: 'currentClassLevelId', type: 'string', required: true },
  ]),
  kbEntry('Get student info and profile by student ID', 'school/GetStudentById', [
    { name: 'id', type: 'string', required: true },
  ]),
  kbEntry('Get student or parent phone numbers by student ID', 'school/GetStudentPhones', [
    { name: 'id', type: 'string', required: true },
  ]),
  kbEntry('Get the number of students in a class', 'school/CountStudentsInClass', [
    { name: 'id', type: 'string', required: true },
    { name: 'classId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
  ]),
  kbEntry('Count students in a class by class ID', 'school/CountStudentsByClass', [
    { name: 'id', type: 'string', required: true },
  ]),
  kbEntry('Count students in a class for a given session and term', 'school/CountStudentsInClassBySession', [
    { name: 'classId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
  ]),
  kbEntry('Get student population statistics', 'school/GetPopulationData'),
  kbEntry('Get student gender distribution statistics', 'school/GetGenderStat'),

  // Staff
  kbEntry('Get list of active staff members', 'school/GetStaffList'),
  kbEntry('Get all staff records', 'school/GetAllStaff'),
  kbEntry('Get list of deactivated staff', 'school/GetDeactivatedStaffList'),
  kbEntry('Get staff member info by staff ID', 'school/GetStaffById', [
    { name: 'id', type: 'string', required: true },
  ]),
  kbEntry('Get subjects assigned to staff members', 'school/GetStaffAssignedSubjects', [
    { name: 'level', type: 'string', required: false },
  ]),

  // Subjects, Academic Records, Results & Mastersheets
  kbEntry('Get list of all subjects', 'school/GetSubjects'),
  kbEntry('Get subjects offered in a specific class', 'school/GetSubjectByClass', [
    { name: 'classId', type: 'string', required: true },
  ]),
  kbEntry('Get subjects registered by a specific student', 'school/GetStudentSubjects', [
    { name: 'studentId', type: 'string', required: true },
  ]),
  kbEntry('Get subject results for a class in a session and term', 'school/GetResultsByClass', [
    { name: 'currentClassId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
    { name: 'subjectId', type: 'string', required: true },
  ]),
  kbEntry('Get a student academic results and records for a class, session, and term', 'school/GetResultsByStudent', [
    { name: 'currentClassId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
    { name: 'studentId', type: 'string', required: true },
  ]),
  kbEntry('Get a student full report card and results page', 'school/GetResultsPage', 'getStudentAsPDF', [
    { name: 'currentClassId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
    { name: 'studentId', type: 'string', required: true },
  ]),
  kbEntry('Get a student annual results report', 'school/GetAnnualResultsPage', 'getAnnualStudentAsPDF', [
    { name: 'currentClassId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'studentId', type: 'string', required: true },
  ]),
  kbEntry('Get the class mastersheet for a session and term', 'school/GetMastersheetByClass', [
    { name: 'currentClassId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
  ]),
  kbEntry('Get the annual mastersheet for a class', 'school/GetAnnualMastersheetByClass', [
    { name: 'currentClassId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
  ]),
  kbEntry('Get class average results for a session and term', 'school/GetResultsAverageByClass', [
    { name: 'currentClassId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
  ]),
  kbEntry('Get academic record chart data for a student', 'school/AcademicRecordChartData', [
    { name: 'currentClassId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
    { name: 'studentId', type: 'string', required: true },
  ]),
  kbEntry('Get overall performance metrics for a class', 'school/GetClassPerformance', [
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
    { name: 'classId', type: 'string', required: true },
  ]),

  // Attendance, Houses, Clubs, Assignments, Billing & Events
  kbEntry('Get class attendance records for a specific date, session, and term', 'school/GetAttendance', [
    { name: 'classId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
    { name: 'today', type: 'string', required: true },
  ]),
  kbEntry('Get list of school houses', 'school/GetHouses'),
  kbEntry('Get students belonging to a specific house', 'school/GetHouseStudents', [
    { name: 'houseId', type: 'string', required: true },
  ]),
  kbEntry('Get list of school clubs', 'school/GetClubs'),
  kbEntry('Get club memberships for students in a class', 'school/GetStudentClubs', [
    { name: 'currentClass', type: 'string', required: true },
  ]),
  kbEntry('Get assignments for a class, session, and term', 'school/GetAssignments', [
    { name: 'classId', type: 'string', required: true },
    { name: 'sessionId', type: 'string', required: true },
    { name: 'term', type: 'string', required: true },
  ]),
  kbEntry('Get school calendar events', 'school/GetCalendarEvents'),
  kbEntry('Get school noticeboard announcements', 'school/GetNoticeboard'),
  kbEntry('Get school billing and fee data', 'school/GetBillingData'),
  kbEntry('Check outstanding payment status', 'school/PaymentOutstandingStatus'),
];

// ---------------------------------------------------------------------------
// Startup Initialization: Pre-compute Embeddings Once
// ---------------------------------------------------------------------------
async function initializeEmbeddings() {
  const ai = getGeminiClient();
  const total = qaKnowledgeBase.length;

  console.log(`Generating embeddings for ${total} Q&A entries using ${EMBEDDING_MODEL}...`);

  for (let start = 0; start < total; start += EMBEDDING_BATCH_SIZE) {
    const batch = qaKnowledgeBase.slice(start, start + EMBEDDING_BATCH_SIZE);
    const response = await ai.models.embedContent({
      model: EMBEDDING_MODEL,
      contents: batch.map((entry) => entry.question),
    });

    if (!response?.embeddings || response.embeddings.length !== batch.length) {
      throw new AppError('Unexpected embedding response from Gemini API during startup.', 500);
    }

    batch.forEach((entry, idx) => {
      entry.embedding = response.embeddings[idx].values;
    });
  }

  console.log('All Q&A embeddings pre-computed and cached in memory.');
}

// ---------------------------------------------------------------------------
// Express App & Middleware
// ---------------------------------------------------------------------------
const app = express();

app.use(cors());
app.use(express.json({ limit: '2mb' }));

let embeddingsInitPromise = null;

async function ensureEmbeddingsReady() {
  if (qaKnowledgeBase.every((entry) => Array.isArray(entry.embedding))) {
    return;
  }
  if (!embeddingsInitPromise) {
    embeddingsInitPromise = initializeEmbeddings().catch((err) => {
      embeddingsInitPromise = null;
      throw err;
    });
  }
  await embeddingsInitPromise;
}

// Health check
app.get('/health', async (_req, res, next) => {
  try {
    await ensureEmbeddingsReady();
    const ready = qaKnowledgeBase.every((entry) => Array.isArray(entry.embedding));
    res.status(ready ? 200 : 503).json({
      status: ready ? 'ok' : 'initializing',
      indexedQuestions: qaKnowledgeBase.length,
    });
  } catch (err) {
    next(err);
  }
});

async function findBestQaMatch(question) {
  await ensureEmbeddingsReady();
  const ai = getGeminiClient();
  const embedResponse = await ai.models.embedContent({
    model: EMBEDDING_MODEL,
    contents: question.trim(),
  });

  const queryVector = embedResponse?.embeddings?.[0]?.values;
  if (!Array.isArray(queryVector) || queryVector.length === 0) {
    throw new AppError('Failed to generate embedding for the user question.', 500);
  }

  const scored = [];
  for (const entry of qaKnowledgeBase) {
    if (!entry.embedding) continue;
    const score = similarity(queryVector, entry.embedding);
    if (typeof score === 'number') {
      scored.push({ entry, score });
    }
  }

  scored.sort((a, b) => b.score - a.score);
  const top = scored[0];
  const bestScore = top ? top.score : -1;
  const bestEntry = top ? top.entry : null;
  const topMatches = scored.slice(0, 5).map((item) => ({
    question: item.entry.question,
    endpoint: item.entry.endpoint,
    functionName: item.entry.functionName ?? null,
    parameters: item.entry.parameters,
    answer: item.entry.answer,
    confidence: Number(item.score.toFixed(4)),
  }));

  const confidence = bestScore > 0 ? Number(bestScore.toFixed(4)) : 0;
  if (bestEntry && bestScore >= CONFIDENCE_THRESHOLD) {
    return {
      matched: true,
      answer: bestEntry.answer,
      endpoint: bestEntry.endpoint,
      functionName: bestEntry.functionName ?? null,
      parameters: bestEntry.parameters,
      confidence,
      topMatches,
    };
  }
  return {
    matched: false,
    answer: null,
    endpoint: null,
    functionName: null,
    parameters: [],
    confidence,
    topMatches,
  };
}

// ---------------------------------------------------------------------------
// Feature 1: In-Memory Semantic Search (POST /api/ask)
// ---------------------------------------------------------------------------
app.post('/api/ask', async (req, res, next) => {
  try {
    const { question } = req.body ?? {};

    if (typeof question !== 'string' || question.trim().length === 0) {
      throw new AppError('Request body must include a non-empty "question" string.', 400);
    }

    const kbMatch = await findBestQaMatch(question);
    if (kbMatch.matched) {
      return res.status(200).json({
        answer: kbMatch.answer,
        endpoint: kbMatch.endpoint,
        functionName: kbMatch.functionName ?? null,
        parameters: kbMatch.parameters,
        matched: true,
        confidence: kbMatch.confidence,
      });
    }

    const ai = getGeminiClient();
    const genResponse = await ai.models.generateContent({
      model: GEMINI_MODEL,
      contents: question.trim(),
    });
    const fallbackText = genResponse?.text?.trim() || FALLBACK_ANSWER;

    return res.status(200).json({
      answer: fallbackText,
      matched: false,
      confidence: kbMatch.confidence,
    });
  } catch (err) {
    next(err);
  }
});

// ---------------------------------------------------------------------------
// Feature 1b: Multi-Turn AI Chat with Clarification & File Export (POST /api/chat)
// ---------------------------------------------------------------------------
app.post('/api/chat', async (req, res, next) => {
  try {
    debugger
    const { sessionId, message, selectedOptionId, parameterValues } = req.body ?? {};

    const hasMessage = typeof message === 'string' && message.trim().length > 0;
    const hasOption =
      typeof selectedOptionId === 'string' && selectedOptionId.trim().length > 0;
    const hasParams =
      parameterValues &&
      typeof parameterValues === 'object' &&
      !Array.isArray(parameterValues) &&
      Object.keys(parameterValues).length > 0;

    if (!hasMessage && !hasOption && !hasParams) {
      throw new AppError(
        'Request body must include a non-empty "message", "selectedOptionId", or "parameterValues".',
        400
      );
    }

    const ai = getGeminiClient();
    const result = await handleChatMessage({
      sessionId: typeof sessionId === 'string' ? sessionId : undefined,
      message: typeof message === 'string' ? message : '',
      selectedOptionId: typeof selectedOptionId === 'string' ? selectedOptionId : undefined,
      parameterValues: hasParams ? parameterValues : undefined,
      ai,
      geminiModel: GEMINI_MODEL,
      findBestQaMatch,
    });

    return res.status(200).json(result);
  } catch (err) {
    next(err);
  }
});

// ---------------------------------------------------------------------------
// File Download (GET /api/files/:fileId)
// ---------------------------------------------------------------------------
app.get('/api/files/:fileId', (req, res, next) => {
  try {
    const file = getStoredFile(req.params.fileId);
    if (!file) {
      throw new AppError('File not found or expired.', 404);
    }

    res.setHeader('Content-Type', file.mimeType);
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="${file.filename}"`
    );
    res.setHeader('Content-Length', String(file.sizeBytes));
    return res.status(200).send(file.buffer);
  } catch (err) {
    next(err);
  }
});

// ---------------------------------------------------------------------------
// User Feedback (POST /api/feedback)
// ---------------------------------------------------------------------------
app.post('/api/feedback', (req, res, next) => {
  try {
    const { sessionId, messageId, rating, comment } = req.body ?? {};

    if (typeof messageId !== 'string' || messageId.trim().length === 0) {
      throw new AppError('Request body must include a non-empty "messageId".', 400);
    }
    if (rating !== 'up' && rating !== 'down') {
      throw new AppError('Rating must be either "up" or "down".', 400);
    }

    const saved = recordFeedback({ sessionId, messageId, rating, comment });
    return res.status(200).json({ status: 'ok', feedback: saved });
  } catch (err) {
    next(err);
  }
});

// ---------------------------------------------------------------------------
// Feature 2: Casual Text Arranger (POST /api/arrange-text)
// ---------------------------------------------------------------------------
app.post('/api/arrange-text', async (req, res, next) => {
  try {
    const payload = req.body;

    if (
      payload === null ||
      typeof payload !== 'object' ||
      Array.isArray(payload) ||
      Object.keys(payload).length === 0
    ) {
      throw new AppError('Request body must be a non-empty JSON object.', 400);
    }

    const groq = getGroqClient();
    const completion = await groq.chat.completions.create({
      model: GROQ_MODEL,
      temperature: 0.1,
      max_tokens: 60,
      messages: [
        { role: 'system', content: TEXT_ARRANGER_SYSTEM_PROMPT },
        { role: 'user', content: JSON.stringify(payload) },
      ],
    });

    const formattedText = completion?.choices?.[0]?.message?.content?.trim();
    if (!formattedText) {
      throw new AppError('Groq returned an empty response.', 500);
    }

    return res.status(200).json({ text: formattedText });
  } catch (err) {
    next(err);
  }
});

// ---------------------------------------------------------------------------
// Feature 3: Organize GradeX API Response Data (POST /api/organize-data)
// ---------------------------------------------------------------------------
app.post('/api/organize-data', async (req, res, next) => {
  try {
    const { sessionId, question, endpoint, data } = req.body ?? {};

    if (data === undefined) {
      throw new AppError('Request body must include "data".', 400);
    }

    if (data === null || (Array.isArray(data) && data.length === 0)) {
      const emptyText = 'No records were found for that request.';
      storeSessionApiData({
        sessionId,
        endpoint,
        question,
        data,
        organizedText: emptyText,
      });
      return res.status(200).json({
        text: emptyText,
      });
    }

    if (typeof data === 'number' || typeof data === 'boolean') {
      const label = question ? `Result for "${question}": ` : '';
      const primitiveText = `${label}${data}`;
      storeSessionApiData({
        sessionId,
        endpoint,
        question,
        data,
        organizedText: primitiveText,
      });
      return res.status(200).json({
        text: primitiveText,
      });
    }

    const ai = getGeminiClient();
    const serialized = JSON.stringify(data, null, 2);
    const truncatedData =
      serialized.length > 30000
        ? `${serialized.slice(0, 30000)}\n... (truncated)`
        : serialized;

    const prompt = `You are a data presentation assistant for a school management system (GradeXCloud).
An admin asked: ${JSON.stringify(question || 'Retrieve data')}
API endpoint called: ${endpoint || 'unknown'}

Raw JSON data returned by the API:
${truncatedData}

Organize this data clearly and concisely for the admin:
- Do not mention JSON, keys, arrays, or technical jargon.
- If it is a list of items (students, classes, staff, subjects, etc.), present a clean bulleted or numbered list with the most useful fields (e.g. name, ID, class, email, score) and include the total count.
- If it is a single record or summary object, present the key details cleanly.
- Keep it accurate to the provided data—never invent fields or values.`;

    const genResponse = await ai.models.generateContent({
      model: GEMINI_MODEL,
      contents: prompt,
    });

    const organizedText = genResponse?.text?.trim();
    if (!organizedText) {
      throw new AppError('Gemini returned an empty response while organizing data.', 500);
    }

    storeSessionApiData({
      sessionId,
      endpoint,
      question,
      data,
      organizedText,
    });

    return res.status(200).json({ text: organizedText });
  } catch (err) {
    next(err);
  }
});

// ---------------------------------------------------------------------------
// 404 Handler
// ---------------------------------------------------------------------------
app.use((_req, _res, next) => {
  next(new AppError('Route not found.', 404));
});

// ---------------------------------------------------------------------------
// Global Error-Catching Middleware
// ---------------------------------------------------------------------------
app.use((err, _req, res, _next) => {
  // Handle malformed JSON bodies from express.json()
  if (err instanceof SyntaxError && err.status === 400 && 'body' in err) {
    return res.status(400).json({ error: 'Invalid JSON payload.' });
  }

  // Handle request payload size limit exceeded
  if (err.type === 'entity.too.large') {
    return res.status(400).json({ error: 'Request payload exceeds the 2mb limit.' });
  }

  const statusCode = err.statusCode || err.status || 500;
  const isServerError = statusCode >= 500;

  if (isServerError) {
    console.error('[Server Error]', err);
  }

  return res.status(statusCode).json({
    error:
      isServerError && process.env.NODE_ENV === 'production'
        ? 'An internal API processing error occurred.'
        : err.message || 'An unexpected error occurred.',
  });
});

// ---------------------------------------------------------------------------
// Server Lifecycle
// ---------------------------------------------------------------------------
async function startServer() {
  try {
    if (!process.env.GEMINI_API_KEY || !process.env.GROQ_API_KEY) {
      throw new AppError(
        'Missing required API keys. Ensure GEMINI_API_KEY and GROQ_API_KEY are set in .env.',
        500
      );
    }

    await initializeEmbeddings();

    const server = app.listen(PORT, () => {
      console.log(`AI Dual-Purpose Backend listening on http://localhost:${PORT}`);
    });

    const shutdown = (signal) => {
      console.log(`\nReceived ${signal}. Shutting down gracefully...`);
      server.close(() => process.exit(0));
    };

    process.on('SIGINT', () => shutdown('SIGINT'));
    process.on('SIGTERM', () => shutdown('SIGTERM'));
  } catch (err) {
    console.error('Failed to start server:', err.message);
    process.exit(1);
  }
}

if (!process.env.VERCEL) {
  startServer();
}

export default app;

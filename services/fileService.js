import crypto from 'node:crypto';
import PDFDocument from 'pdfkit';
import ExcelJS from 'exceljs';

const FILE_TTL_MS = 60 * 60 * 1000; // 1 hour
const fileStore = new Map();

function pruneExpiredFiles() {
  const now = Date.now();
  for (const [id, entry] of fileStore.entries()) {
    if (entry.expiresAt <= now) {
      fileStore.delete(id);
    }
  }
}

function registerFile(buffer, filename, mimeType) {
  pruneExpiredFiles();
  const fileId = crypto.randomUUID();
  const sizeBytes = buffer.length;
  fileStore.set(fileId, {
    buffer,
    filename,
    mimeType,
    sizeBytes,
    expiresAt: Date.now() + FILE_TTL_MS,
  });

  return {
    type: 'file',
    fileId,
    filename,
    mimeType,
    sizeBytes,
    downloadUrl: `/api/files/${fileId}`,
  };
}

export function getStoredFile(fileId) {
  pruneExpiredFiles();
  return fileStore.get(fileId) ?? null;
}

function sanitizeFilename(raw, ext) {
  const base = (raw || 'export')
    .replace(/[^a-zA-Z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .toLowerCase();
  const cleanBase = base.endsWith(ext) ? base.slice(0, -ext.length) : base;
  return `${cleanBase || 'export'}${ext}`;
}

export async function createPdfFile({
  filename,
  title = 'AI Report',
  subtitle = '',
  summary = '',
  tableHeaders = [],
  tableRows = [],
}) {
  const safeName = sanitizeFilename(filename || title, '.pdf');

  const buffer = await new Promise((resolve, reject) => {
    const doc = new PDFDocument({ margin: 48, size: 'A4' });
    const chunks = [];
    doc.on('data', (chunk) => chunks.push(chunk));
    doc.on('end', () => resolve(Buffer.concat(chunks)));
    doc.on('error', reject);

    doc.fontSize(20).fillColor('#111827').text(title);
    if (subtitle) {
      doc.moveDown(0.3).fontSize(11).fillColor('#4b5563').text(subtitle);
    }
    doc
      .moveDown(0.3)
      .fontSize(9)
      .fillColor('#6b7280')
      .text(`Generated ${new Date().toLocaleString()}`);

    doc.moveDown(1);

    if (summary) {
      doc.fontSize(11).fillColor('#1f2937').text(summary, { lineGap: 4 });
      doc.moveDown(1);
    }

    if (Array.isArray(tableHeaders) && tableHeaders.length > 0) {
      const colCount = tableHeaders.length;
      const usableWidth = doc.page.width - doc.page.margins.left - doc.page.margins.right;
      const colWidth = usableWidth / colCount;

      const drawRow = (cells, isHeader = false) => {
        const y = doc.y;
        if (isHeader) {
          doc
            .rect(doc.page.margins.left, y - 3, usableWidth, 20)
            .fill('#f3f4f6');
        }
        doc
          .fontSize(10)
          .fillColor(isHeader ? '#111827' : '#374151');

        cells.forEach((cell, idx) => {
          doc.text(String(cell ?? ''), doc.page.margins.left + idx * colWidth + 4, y, {
            width: colWidth - 8,
            ellipsis: true,
            lineBreak: false,
          });
        });
        doc.y = y + 20;
      };

      drawRow(tableHeaders, true);
      for (const row of tableRows || []) {
        if (doc.y > doc.page.height - doc.page.margins.bottom - 30) {
          doc.addPage();
        }
        drawRow(Array.isArray(row) ? row : [], false);
      }
    }

    doc.end();
  });

  return registerFile(buffer, safeName, 'application/pdf');
}

export async function createExcelFile({
  filename,
  sheetName = 'Report',
  columns = [],
  rows = [],
}) {
  const safeName = sanitizeFilename(filename || sheetName, '.xlsx');
  const workbook = new ExcelJS.Workbook();
  workbook.creator = 'AI Assistant Portal';
  workbook.created = new Date();

  const sheet = workbook.addWorksheet(String(sheetName).slice(0, 31) || 'Report');

  if (Array.isArray(columns) && columns.length > 0) {
    sheet.columns = columns.map((col, idx) => ({
      header: String(col),
      key: `col_${idx}`,
      width: Math.max(14, String(col).length + 6),
    }));

    const headerRow = sheet.getRow(1);
    headerRow.font = { bold: true };
    headerRow.fill = {
      type: 'pattern',
      pattern: 'solid',
      fgColor: { argb: 'FFE5E7EB' },
    };
  }

  for (const row of rows || []) {
    if (Array.isArray(row)) {
      sheet.addRow(row);
    } else if (row && typeof row === 'object') {
      sheet.addRow(Object.values(row));
    }
  }

  const arrayBuffer = await workbook.xlsx.writeBuffer();
  const buffer = Buffer.from(arrayBuffer);

  return registerFile(
    buffer,
    safeName,
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
  );
}

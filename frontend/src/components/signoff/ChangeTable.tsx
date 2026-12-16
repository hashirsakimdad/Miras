import { FIELD_LABELS, type Field } from "@/lib/schemas";
import type { FieldDecision } from "@/lib/store";

type Row = {
  field: Field;
  finalValue: string;
  decision?: FieldDecision;
};

type Props = {
  rows: Row[];
};

export default function ChangeTable({ rows }: Props) {
  return (
    <div className="overflow-x-auto rounded-[12px] border border-line bg-surface">
      <table className="min-w-full text-left text-sm">
        <thead>
          <tr className="border-b border-line bg-surface-muted">
            <th className="px-3 py-2.5 font-medium">Field</th>
            <th className="px-3 py-2.5 font-medium">OCR read</th>
            <th className="px-3 py-2.5 font-medium">Restored</th>
            <th className="px-3 py-2.5 font-medium">Final</th>
            <th className="px-3 py-2.5 font-medium">Action</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ field, finalValue, decision }) => (
            <tr key={field.id} className="border-b border-line last:border-0">
              <td className="px-3 py-2.5">{FIELD_LABELS[field.column]}</td>
              <td className="px-3 py-2.5 font-urdu" dir="rtl">
                {field.ocrValue}
              </td>
              <td className="bg-amber-bg px-3 py-2.5 font-urdu text-amber" dir="rtl">
                {field.restoredValue}
              </td>
              <td className="px-3 py-2.5 font-urdu font-semibold" dir="rtl">
                {finalValue}
              </td>
              <td className={`px-3 py-2.5 ${decision && decision !== "flagged" ? "text-muted" : "font-medium text-danger"}`}>
                {/* No decision must never read as approved: these fields block sign-off. */}
                {decision === "edited"
                  ? "Edited"
                  : decision === "manual"
                    ? "Manual entry"
                    : decision === "flagged"
                      ? "Flagged"
                      : decision === "approved"
                        ? "Approved"
                        : "Not reviewed"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

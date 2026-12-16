"use client";

import { Check } from "@phosphor-icons/react";
import type { Field, Page } from "@/lib/schemas";

type Props = {
  page: Page;
  selectedId: string | null;
  onSelect: (fieldId: string) => void;
};

const COLUMNS: { key: Field["column"]; label: string }[] = [
  { key: "khewat", label: "Khewat" },
  { key: "owner", label: "Owner name and parentage" },
  { key: "share", label: "Share" },
  { key: "area", label: "Area K-M-S" },
];

export default function JamabandiTable({ page, selectedId, onSelect }: Props) {
  const ownerFields = page.fields.filter((f) => !f.line); // khasra lines have their own table
  const rows = Array.from(new Set(ownerFields.map((f) => f.row))).sort((a, b) => a - b);

  return (
    <div className="overflow-x-auto rounded-[12px] border border-line bg-surface">
      <table className="min-w-full border-collapse text-sm" dir="rtl">
        <thead>
          <tr className="border-b border-line bg-surface-muted text-right">
            {COLUMNS.map((c) => (
              <th key={c.key} className="px-3 py-2.5 font-medium">
                {c.label}
              </th>
            ))}
            <th className="px-3 py-2.5 font-medium">Status</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((rowNo) => {
            const rowFields = ownerFields.filter((f) => f.row === rowNo);
            const worst =
              rowFields.find((f) => f.flag === "illegible") ||
              rowFields.find((f) => f.flag === "math_error") ||
              rowFields.find((f) => f.flag === "reconstructed") ||
              rowFields.find((f) => f.flag === "unsure") ||
              rowFields[0];
            const tint =
              worst?.flag === "math_error" || worst?.flag === "illegible"
                ? "bg-danger-bg"
                : worst?.flag === "reconstructed" || worst?.flag === "unsure"
                  ? "bg-amber-bg"
                  : "";
            const selected = rowFields.some((f) => f.id === selectedId);
            return (
              <tr
                key={rowNo}
                className={[
                  "border-b border-line transition-soft",
                  tint,
                  selected ? "outline outline-2 outline-offset-[-2px] outline-fg" : "",
                ].join(" ")}
                onClick={() => worst && onSelect(worst.id)}
              >
                {COLUMNS.map((c) => {
                  const field = rowFields.find((f) => f.column === c.key);
                  const value = field?.restoredValue ?? (c.key === "khewat" ? page.khewat : "-");
                  const mono = c.key === "share" || c.key === "area" || c.key === "khewat";
                  return (
                    <td
                      key={c.key}
                      className={[
                        "px-3 py-2 align-middle",
                        mono ? "tabular text-left" : "font-urdu",
                      ].join(" ")}
                    >
                      {value}
                    </td>
                  );
                })}
                <td className="px-3 py-2 text-left">
                  <RowStatus flag={worst?.flag ?? "ok"} />
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function RowStatus({ flag }: { flag: Field["flag"] }) {
  if (flag === "ok") {
    return <Check size={16} weight="regular" className="text-ok" />;
  }
  if (flag === "reconstructed") {
    return <span className="text-sm font-medium text-amber">Reconstructed</span>;
  }
  if (flag === "unsure") {
    return <span className="text-sm font-medium text-amber">Check reading</span>;
  }
  if (flag === "math_error") {
    return <span className="text-sm font-medium text-danger">Math check</span>;
  }
  return <span className="text-sm font-medium text-danger">Illegible</span>;
}

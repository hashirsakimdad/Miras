"use client";

import { Check } from "@phosphor-icons/react";
import type { Field, Page } from "@/lib/schemas";

type Props = {
  page: Page;
  selectedId: string | null;
  onSelect: (fieldId: string) => void;
};

const ORDER: Field["flag"][] = [
  "illegible",
  "math_error",
  "reconstructed",
  "unsure",
];

/** The khasra and area columns: one line per khasra (field), grouped by holding, its written total last. */
export default function KhasraTable({ page, selectedId, onSelect }: Props) {
  const fields = page.fields.filter((f) => f.line);
  if (!fields.length) return null;
  const lines = Array.from(new Set(fields.map((f) => f.line as string)));
  const holdings = Array.from(new Set(fields.map((f) => f.khewat ?? "")));

  return (
    <div className="overflow-x-auto rounded-[12px] border border-line bg-surface">
      <table className="min-w-full border-collapse text-sm" dir="rtl">
        <thead>
          <tr className="border-b border-line bg-surface-muted text-right">
            <th className="px-3 py-2.5 font-medium">Khewat</th>
            <th className="px-3 py-2.5 font-medium">Khasra no.</th>
            <th className="px-3 py-2.5 font-medium">Area K-M-S</th>
            <th className="px-3 py-2.5 font-medium">Status</th>
          </tr>
        </thead>
        <tbody>
          {holdings.flatMap((khewat) =>
            lines
              .filter(
                (id) =>
                  fields.find((f) => f.line === id)?.khewat === khewat ||
                  (!khewat && !fields.find((f) => f.line === id)?.khewat),
              )
              .map((id, i) => {
                const lineFields = fields.filter((f) => f.line === id);
                const khasra = lineFields.find((f) => f.column === "khasra");
                const area = lineFields.find((f) => f.column === "khasra_area");
                const worst =
                  ORDER.map((flag) =>
                    lineFields.find((f) => f.flag === flag),
                  ).find(Boolean) ?? lineFields[0];
                const total = !!khasra?.total;
                const tint =
                  worst.flag === "math_error" || worst.flag === "illegible"
                    ? "bg-danger-bg"
                    : worst.flag === "reconstructed" || worst.flag === "unsure"
                      ? "bg-amber-bg"
                      : "";
                const selected = lineFields.some((f) => f.id === selectedId);
                return (
                  <tr
                    key={id}
                    className={[
                      "border-b border-line transition-soft",
                      total ? "border-t-2 border-t-fg font-semibold" : "",
                      tint,
                      selected
                        ? "outline outline-2 outline-offset-[-2px] outline-fg"
                        : "",
                    ].join(" ")}
                    onClick={() => onSelect(worst.id)}
                  >
                    <td className="tabular px-3 py-2 text-left">
                      {i === 0 ? khewat || "—" : ""}
                    </td>
                    <td
                      className={`px-3 py-2 ${total ? "font-urdu" : "tabular text-left"}`}
                    >
                      {khasra?.restoredValue || "—"}
                    </td>
                    <td className="tabular px-3 py-2 text-left">
                      {area?.restoredValue || "—"}
                    </td>
                    <td className="px-3 py-2 text-left">
                      {worst.flag === "ok" ? (
                        <Check size={16} weight="regular" className="text-ok" />
                      ) : worst.flag === "math_error" ? (
                        <span className="text-sm font-medium text-danger">
                          Math check
                        </span>
                      ) : worst.flag === "illegible" ? (
                        <span className="text-sm font-medium text-danger">
                          Illegible
                        </span>
                      ) : (
                        <span className="text-sm font-medium text-amber">
                          {worst.flag === "reconstructed"
                            ? "Reconstructed"
                            : "Check reading"}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              }),
          )}
        </tbody>
      </table>
      <p className="border-t border-line px-3 py-2 text-[12px] text-muted">
        A line whose khasra cell is empty or reads میزان is the holding&apos;s
        written total; its areas above must add up to it.
      </p>
    </div>
  );
}

"use client";

import type { RecordStatus } from "@/lib/schemas";

type Props = {
  status: RecordStatus | "all";
  mauza: string;
  year: string;
  mauzas: string[];
  years: string[];
  onStatus: (v: RecordStatus | "all") => void;
  onMauza: (v: string) => void;
  onYear: (v: string) => void;
};

const STATUSES: { value: RecordStatus | "all"; label: string }[] = [
  { value: "all", label: "All" },
  { value: "sealed", label: "Sealed" },
  { value: "in_review", label: "In review" },
  { value: "needs_manual_entry", label: "Needs manual entry" },
];

export default function FilterChips({
  status,
  mauza,
  year,
  mauzas,
  years,
  onStatus,
  onMauza,
  onYear,
}: Props) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      {STATUSES.map((s) => (
        <Chip key={s.value} active={status === s.value} onClick={() => onStatus(s.value)}>
          {s.label}
        </Chip>
      ))}
      <span className="mx-1 h-4 w-px bg-line" />
      <Chip active={mauza === "all"} onClick={() => onMauza("all")}>
        Mauza
      </Chip>
      {mauzas.map((m) => (
        <Chip key={m} active={mauza === m} onClick={() => onMauza(m)}>
          {m}
        </Chip>
      ))}
      <span className="mx-1 h-4 w-px bg-line" />
      <Chip active={year === "all"} onClick={() => onYear("all")}>
        Year
      </Chip>
      {years.map((y) => (
        <Chip key={y} active={year === y} onClick={() => onYear(y)}>
          {y}
        </Chip>
      ))}
    </div>
  );
}

function Chip({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={[
        "min-h-9 rounded-[8px] border px-3 text-sm transition-soft",
        active
          ? "border-fg bg-surface-muted font-medium text-fg"
          : "border-line bg-surface text-muted hover:text-fg",
      ].join(" ")}
    >
      {children}
    </button>
  );
}

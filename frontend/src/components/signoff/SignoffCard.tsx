"use client";

import Button from "@/components/ui/Button";
import Card from "@/components/ui/Card";
import { Input, TextArea } from "@/components/ui/Input";

type Props = {
  clerkName: string;
  halqa: string;
  remarks: string;
  khasraTotal: string;
  confirmed: boolean;
  scanSha256: string;
  canSeal: boolean;
  sealing: boolean;
  error?: string | null;
  onClerkName: (v: string) => void;
  onHalqa: (v: string) => void;
  onRemarks: (v: string) => void;
  onKhasraTotal: (v: string) => void;
  onConfirmed: (v: boolean) => void;
  onSeal: () => void;
};

export default function SignoffCard({
  clerkName,
  halqa,
  remarks,
  khasraTotal,
  confirmed,
  scanSha256,
  canSeal,
  sealing,
  error,
  onClerkName,
  onHalqa,
  onRemarks,
  onKhasraTotal,
  onConfirmed,
  onSeal,
}: Props) {
  return (
    <Card className="space-y-4 p-4">
      <h2 className="text-[16px] font-semibold">Sign-off</h2>
      <Input label="Clerk" value={clerkName} onChange={(e) => onClerkName(e.target.value)} />
      <Input label="Halqa" value={halqa} onChange={(e) => onHalqa(e.target.value)} />
      <Input
        label="Khasra total (kanal-marla-sarsahi)"
        value={khasraTotal}
        onChange={(e) => onKhasraTotal(e.target.value)}
        placeholder="As written on the register, e.g. 9-1-4"
        dir="ltr"
      />
      <TextArea
        label="Remarks"
        value={remarks}
        onChange={(e) => onRemarks(e.target.value)}
        placeholder="Optional notes for the audit trail"
      />
      <label className="flex items-start gap-3 text-sm">
        <input
          type="checkbox"
          className="mt-1 h-4 w-4 rounded border-line"
          checked={confirmed}
          onChange={(e) => onConfirmed(e.target.checked)}
        />
        <span>I checked every changed field against the original scan.</span>
      </label>
      <div className="rounded-[8px] border border-line bg-surface-muted px-3 py-2">
        <p className="text-[12px] text-muted">Scan SHA-256</p>
        <p className="break-all text-[12px] tabular">{scanSha256}</p>
      </div>
      <Button className="w-full" disabled={!canSeal || sealing} onClick={onSeal}>
        {sealing ? "Sealing…" : "Seal record"}
      </Button>
      <p className="text-[12px] text-muted">
        Sealing exports signed PDF + JSON and locks the record.
      </p>
      {error ? <p className="text-sm text-danger">{error}</p> : null}
    </Card>
  );
}

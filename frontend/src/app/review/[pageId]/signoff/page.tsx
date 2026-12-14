"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useParams, useRouter } from "next/navigation";
import { useMemo, useState } from "react";
import { DEFAULT_CLERK, getPage, sealRecord } from "@/lib/api";
import type { AuditEntry } from "@/lib/schemas";
import { useReviewStore } from "@/lib/store";
import ChangeTable from "@/components/signoff/ChangeTable";
import SignoffCard from "@/components/signoff/SignoffCard";
import StatStrip from "@/components/signoff/StatStrip";

export default function SignoffPage() {
  const params = useParams<{ pageId: string }>();
  const pageId = params.pageId;
  const router = useRouter();

  const [clerkName, setClerkName] = useState(DEFAULT_CLERK.name);
  const [halqa, setHalqa] = useState(DEFAULT_CLERK.halqa);
  const [khasraTotal, setKhasraTotal] = useState("");
  const [remarks, setRemarks] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const decisions = useReviewStore((s) => s.decisions);
  const finals = useReviewStore((s) => s.finals);
  const allFlaggedResolved = useReviewStore((s) => s.allFlaggedResolved);

  const pageQuery = useQuery({
    queryKey: ["page", pageId],
    queryFn: () => getPage(pageId),
  });

  const page = pageQuery.data;
  const flagged = useMemo(
    () => page?.fields.filter((f) => f.flag !== "ok") ?? [],
    [page],
  );

  const resolved = page ? allFlaggedResolved(page.fields) : false;
  const canSeal = resolved && confirmed && clerkName.trim().length > 0;

  const seal = useMutation({
    mutationFn: async () => {
      if (!page) throw new Error("Missing page");
      const auditLog: AuditEntry[] = flagged.map((f) => ({
        fieldId: f.id,
        original_ocr_value: f.ocrValue,
        restored_ocr_value: f.restoredValue,
        final_clerk_value: finals[f.id] ?? f.restoredValue,
        clerk_id: clerkName,
        timestamp: new Date().toISOString(),
      }));
      return sealRecord(page.id, {
        clerkName,
        halqa,
        remarks,
        khasraTotal,
        confirmed: true as const,
        auditLog,
      });
    },
    onSuccess: () => {
      setToast("Record sealed");
      setTimeout(() => router.push("/records"), 700);
    },
  });

  if (pageQuery.isLoading) {
    return <div className="h-64 animate-pulse rounded-[12px] bg-surface-muted" />;
  }

  if (!page) {
    return <p className="text-sm text-danger">Page not found.</p>;
  }

  const owners = new Set(
    page.fields.filter((f) => f.column === "owner").map((f) => f.restoredValue),
  ).size;

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_340px]">
      <div className="space-y-4">
        <div>
          <h1 className="text-[26px] font-semibold tracking-[-0.02em]">
            Seal Khewat {page.khewat}, {page.mauza}
          </h1>
          <p className="text-sm text-muted">
            {resolved
              ? "All flagged fields have a clerk decision."
              : "Resolve every amber and red field before sealing."}
          </p>
        </div>

        <StatStrip
          stats={[
            { label: "Owners", value: String(owners) },
            { label: "Fields changed", value: String(flagged.length) },
            {
              label: "Shares",
              value: page.checks.shareOk ? "1/1" : page.checks.shareSum,
              ok: page.checks.shareOk,
            },
            {
              label: "Original pixels",
              value: `${(page.originalPixelRatio * 100).toFixed(1)}%`,
              ok: true,
            },
          ]}
        />

        <ChangeTable
          rows={flagged.map((field) => ({
            field,
            finalValue: finals[field.id] ?? field.restoredValue,
            decision: decisions[field.id],
          }))}
        />

        <div className="overflow-hidden rounded-[12px] border border-line bg-viewer-bg p-3">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={page.images.restored}
            alt="Restored page preview"
            className="mx-auto max-h-[420px] object-contain"
          />
        </div>
      </div>

      <SignoffCard
        clerkName={clerkName}
        halqa={halqa}
        remarks={remarks}
        khasraTotal={khasraTotal}
        confirmed={confirmed}
        scanSha256={page.scanSha256}
        canSeal={canSeal}
        sealing={seal.isPending}
        error={
          seal.isError
            ? seal.error instanceof Error
              ? seal.error.message
              : "Seal failed. Check the confirmation and try again."
            : null
        }
        onClerkName={setClerkName}
        onHalqa={setHalqa}
        onRemarks={setRemarks}
        onKhasraTotal={setKhasraTotal}
        onConfirmed={setConfirmed}
        onSeal={() => seal.mutate()}
      />

      {toast ? (
        <div className="fixed right-4 bottom-4 rounded-[8px] border border-line bg-surface px-4 py-3 text-sm shadow-none">
          {toast}
        </div>
      ) : null}
    </div>
  );
}

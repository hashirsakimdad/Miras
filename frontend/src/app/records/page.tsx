"use client";

import { useQuery } from "@tanstack/react-query";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useMemo, useState } from "react";
import { exportRecords, listRecords } from "@/lib/api";
import type { RecordStatus } from "@/lib/schemas";
import FilterChips from "@/components/records/FilterChips";
import RecordsTable from "@/components/records/RecordsTable";
import Button from "@/components/ui/Button";

function RecordsInner() {
  const router = useRouter();
  const params = useSearchParams();
  const q = params.get("q") ?? "";
  const status = (params.get("status") as RecordStatus | "all" | null) ?? "all";
  const mauza = params.get("mauza") ?? "all";
  const year = params.get("year") ?? "all";
  const [page, setPage] = useState(0);

  const query = useQuery({
    queryKey: ["records", q, status, mauza, year],
    queryFn: () => listRecords({ q, status, mauza, year }),
  });

  const rows = query.data ?? [];
  const mauzas = useMemo(
    () => Array.from(new Set((query.data ?? []).map((r) => r.mauza))).sort(),
    [query.data],
  );
  const years = useMemo(
    // Pages uploaded without intake metadata have no year; a blank filter chip is no use.
    () => Array.from(new Set((query.data ?? []).map((r) => r.year).filter(Boolean))).sort(),
    [query.data],
  );

  function patchQuery(next: Record<string, string>) {
    const sp = new URLSearchParams(params.toString());
    for (const [k, v] of Object.entries(next)) {
      if (!v || v === "all") sp.delete(k);
      else sp.set(k, v);
    }
    setPage(0);
    router.push(`/records?${sp.toString()}`);
  }

  async function onExport(format: "json" | "pdf") {
    const files = await exportRecords(
      format,
      rows.map((r) => r.id),
    );
    for (const file of files) {
      const blob = new Blob([file.body], { type: file.mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = file.filename;
      a.click();
      URL.revokeObjectURL(url);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-[26px] font-semibold tracking-[-0.02em]">Records</h1>
          <p className="text-sm text-muted">
            {query.isLoading ? "Loading…" : `${rows.length} records in view`}
          </p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" onClick={() => void onExport("json")}>
            Export JSON
          </Button>
          <Button onClick={() => void onExport("pdf")}>Export PDF</Button>
        </div>
      </div>

      <FilterChips
        status={status}
        mauza={mauza}
        year={year}
        mauzas={mauzas}
        years={years}
        onStatus={(v) => patchQuery({ status: v })}
        onMauza={(v) => patchQuery({ mauza: v })}
        onYear={(v) => patchQuery({ year: v })}
      />

      {query.isLoading ? (
        <div className="h-64 animate-pulse rounded-[12px] bg-surface-muted" />
      ) : (
        <RecordsTable
          rows={rows}
          page={page}
          pageSize={10}
          total={rows.length}
          onPage={setPage}
        />
      )}
    </div>
  );
}

export default function RecordsPage() {
  return (
    <Suspense fallback={<div className="h-64 animate-pulse rounded-[12px] bg-surface-muted" />}>
      <RecordsInner />
    </Suspense>
  );
}

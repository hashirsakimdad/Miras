"use client";

import { useQuery } from "@tanstack/react-query";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import { getPage, listRegisterPages } from "@/lib/api";
import { useHotkeys } from "@/lib/hotkeys";
import { useReviewStore } from "@/lib/store";
import ImageViewer from "@/components/review/ImageViewer";
import Inspector from "@/components/review/Inspector";
import JamabandiTable from "@/components/review/JamabandiTable";
import KhasraTable from "@/components/review/KhasraTable";
import LayerToggle, { type Layer } from "@/components/review/LayerToggle";
import ThumbRail from "@/components/review/ThumbRail";

export default function ReviewPage() {
  const params = useParams<{ pageId: string }>();
  const pageId = params.pageId;
  const router = useRouter();
  const [layer, setLayer] = useState<Layer>("restored");

  const pageQuery = useQuery({
    queryKey: ["page", pageId],
    queryFn: () => getPage(pageId),
  });
  const pagesQuery = useQuery({
    queryKey: ["register-pages", pageId],
    queryFn: () => listRegisterPages(pageId),
  });

  const setPage = useReviewStore((s) => s.setPage);
  const fieldIds = useReviewStore((s) => s.fieldIds);
  const currentIndex = useReviewStore((s) => s.currentIndex);
  const nextFlagged = useReviewStore((s) => s.nextFlagged);
  const prevFlagged = useReviewStore((s) => s.prevFlagged);
  const selectField = useReviewStore((s) => s.selectField);
  const approve = useReviewStore((s) => s.approve);
  const flag = useReviewStore((s) => s.flag);

  useEffect(() => {
    if (pageQuery.data) setPage(pageQuery.data.id, pageQuery.data.fields);
  }, [pageQuery.data, setPage]);

  const selectedId = fieldIds[currentIndex] ?? null;
  const selectedField = useMemo(
    () => pageQuery.data?.fields.find((f) => f.id === selectedId) ?? null,
    [pageQuery.data, selectedId],
  );

  useHotkeys(
    {
      j: () => nextFlagged(),
      k: () => prevFlagged(),
      a: () => {
        if (!selectedId || !pageQuery.data) return;
        const atLast = currentIndex >= fieldIds.length - 1;
        approve(selectedId); // approve() already moves to the next field; advancing here too skipped one
        if (atLast) router.push(`/review/${pageId}/signoff`);
      },
      e: () => {
        const el = document.querySelector<HTMLInputElement>('input[dir="rtl"]');
        el?.focus();
      },
      f: () => {
        if (selectedId) flag(selectedId);
      },
    },
    !!pageQuery.data,
  );

  if (pageQuery.isLoading) {
    return (
      <div className="grid gap-4 lg:grid-cols-[120px_1fr_360px]">
        <div className="h-64 animate-pulse rounded-[12px] bg-surface-muted" />
        <div className="h-[70vh] animate-pulse rounded-[12px] bg-viewer-bg" />
        <div className="h-96 animate-pulse rounded-[12px] bg-surface-muted" />
      </div>
    );
  }

  if (pageQuery.isError || !pageQuery.data) {
    return (
      <p className="text-sm text-danger">
        Could not load this page. {pageQuery.error instanceof Error ? pageQuery.error.message : "Try again from Intake."}
      </p>
    );
  }

  const page = pageQuery.data;
  const src = page.images[layer];

  return (
    <div className="flex flex-col gap-4 lg:flex-row">
      <ThumbRail pages={pagesQuery.data ?? [page]} currentId={page.id} />

      <div className="min-w-0 flex-1 space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h1 className="text-[26px] font-semibold tracking-[-0.02em]">
              {page.mauza}, Khewat {page.khewat}
            </h1>
            <p className="text-sm text-muted">
              Jamabandi {page.year}, page {page.pageNo}
            </p>
          </div>
          <LayerToggle value={layer} onChange={setLayer} />
        </div>

        <ImageViewer
          src={src}
          width={page.size?.width}
          height={page.size?.height}
          fields={page.fields}
          selectedId={selectedId}
          onSelect={selectField}
        />
        <JamabandiTable page={page} selectedId={selectedId} onSelect={selectField} />
        <KhasraTable page={page} selectedId={selectedId} onSelect={selectField} />
      </div>

      <div className="w-full lg:w-[360px] xl:w-[380px]">
        <Inspector
          page={page}
          field={selectedField}
          index={currentIndex}
          total={fieldIds.length || 1}
        />
      </div>
    </div>
  );
}

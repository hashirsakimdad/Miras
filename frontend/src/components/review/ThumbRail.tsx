"use client";

import Link from "next/link";
import type { Page } from "@/lib/schemas";

type Props = {
  pages: Page[];
  currentId: string;
};

export default function ThumbRail({ pages, currentId }: Props) {
  return (
    <aside className="flex w-full gap-2 overflow-x-auto p-2 lg:w-[120px] lg:flex-col lg:overflow-y-auto lg:overflow-x-hidden">
      {pages.map((page) => {
        const active = page.id === currentId;
        return (
          <Link
            key={page.id}
            href={`/review/${page.id}`}
            className={[
              "block shrink-0 overflow-hidden rounded-[8px] border bg-viewer-bg transition-soft",
              active ? "border-2 border-fg" : "border-line",
            ].join(" ")}
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={page.images.restored}
              alt={`Page ${page.pageNo}`}
              className="h-28 w-20 object-cover lg:h-auto lg:w-full"
            />
            <p className="px-1.5 py-1 text-center text-[11px] text-muted tabular">p.{page.pageNo}</p>
          </Link>
        );
      })}
    </aside>
  );
}

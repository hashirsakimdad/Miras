import type { Page } from "@/lib/schemas";

type Props = {
  page: Page;
};

export default function ChecksList({ page }: Props) {
  const items = [
    {
      label: "Shares add up",
      value: page.checks.shareSum,
      ok: page.checks.shareOk,
    },
    {
      label: "Area matches khewat",
      value: `${page.checks.area.kanal}-${page.checks.area.marla}-${page.checks.area.sarsahi}`,
      ok: page.checks.areaOk,
    },
    ...(page.checks.khasraSums
      ? [
          {
            label: "Khasra areas match totals",
            value: `${page.checks.khasraSums.pass}/${page.checks.khasraSums.total}`,
            ok: page.checks.khasraSums.pass === page.checks.khasraSums.total,
          },
        ]
      : []),
    {
      label: "Original pixels",
      value: `${(page.originalPixelRatio * 100).toFixed(1)}%`,
      ok: page.originalPixelRatio >= 0.9,
    },
  ];

  const notes = page.checks.notes ?? [];

  return (
    <div className="space-y-3">
      <ul className="space-y-2">
        {items.map((item) => (
          <li
            key={item.label}
            className="flex items-center justify-between rounded-[8px] border border-line px-3 py-2"
          >
            <span className="text-sm">{item.label}</span>
            <span className={`tabular text-sm font-medium ${item.ok ? "text-ok" : "text-danger"}`}>
              {item.value}
            </span>
          </li>
        ))}
      </ul>
      {notes.length ? (
        <div>
          <p className="mb-1 text-xs font-medium text-muted">Notes to check (do not block sign-off)</p>
          <ul className="space-y-1">
            {notes.map((note) => (
              <li key={note} className="rounded-[8px] bg-surface-muted px-3 py-2 text-[13px] leading-snug">
                {note}
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

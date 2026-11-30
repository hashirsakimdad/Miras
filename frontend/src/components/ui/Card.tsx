import { HTMLAttributes } from "react";

export default function Card({
  className = "",
  ...props
}: HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={[
        "rounded-[12px] border border-line bg-surface",
        className,
      ].join(" ")}
      {...props}
    />
  );
}

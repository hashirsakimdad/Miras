import { ButtonHTMLAttributes, forwardRef } from "react";

type Variant = "primary" | "outline" | "ghost" | "danger";

type Props = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: Variant;
  wide?: boolean;
};

const styles: Record<Variant, string> = {
  primary: "bg-fg text-white hover:opacity-90 disabled:opacity-40",
  outline:
    "bg-surface text-fg border border-line-strong hover:bg-surface-muted disabled:opacity-40",
  ghost: "bg-transparent text-fg hover:bg-surface-muted disabled:opacity-40",
  danger: "bg-danger text-white hover:opacity-90 disabled:opacity-40",
};

const Button = forwardRef<HTMLButtonElement, Props>(function Button(
  { className = "", variant = "primary", wide, type = "button", ...props },
  ref,
) {
  return (
    <button
      ref={ref}
      type={type}
      className={[
        "inline-flex min-h-11 items-center justify-center gap-2 rounded-[8px] px-3.5 text-sm font-medium transition-soft",
        wide ? "flex-1" : "",
        styles[variant],
        className,
      ].join(" ")}
      {...props}
    />
  );
});

export default Button;

import type { HTMLAttributes } from "react";
import { cn } from "../lib/cn.ts";

export interface CardProps extends HTMLAttributes<HTMLDivElement> {
  selected?: boolean;
  subtle?: boolean;
}

/** Sharp 1px-bordered monochrome surface card. */
export function Card({ selected = false, subtle = false, className, ...rest }: CardProps) {
  return (
    <div
      className={cn(
        "rounded-[var(--radius-md)] border transition-colors",
        subtle ? "bg-[var(--surface-subtle)]" : "bg-[var(--surface-elevated)]",
        selected ? "border-[var(--border-strong)]" : "border-[var(--border-default)]",
        className,
      )}
      {...rest}
    />
  );
}

export type CardHeaderProps = HTMLAttributes<HTMLDivElement>;

export function CardHeader({ className, ...rest }: CardHeaderProps) {
  return (
    <div
      className={cn(
        "flex flex-col gap-1 border-b border-[var(--border-subtle)] px-4 py-3",
        className,
      )}
      {...rest}
    />
  );
}

export type CardTitleProps = HTMLAttributes<HTMLHeadingElement>;

export function CardTitle({ className, ...rest }: CardTitleProps) {
  return (
    <h3
      className={cn(
        "text-[15px] leading-[1.45] font-semibold tracking-tight text-[var(--fg-primary)]",
        className,
      )}
      {...rest}
    />
  );
}

export type CardDescriptionProps = HTMLAttributes<HTMLParagraphElement>;

export function CardDescription({ className, ...rest }: CardDescriptionProps) {
  return (
    <p className={cn("text-xs leading-relaxed text-[var(--fg-muted)]", className)} {...rest} />
  );
}

export type CardContentProps = HTMLAttributes<HTMLDivElement>;

export function CardContent({ className, ...rest }: CardContentProps) {
  return <div className={cn("p-4", className)} {...rest} />;
}

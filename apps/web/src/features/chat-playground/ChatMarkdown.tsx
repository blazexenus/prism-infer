import type { ComponentPropsWithoutRef } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

const MARKDOWN_COMPONENTS = {
  p(props: ComponentPropsWithoutRef<"p">) {
    return (
      <p className="mb-2.5 last:mb-0 leading-relaxed text-sm text-[var(--fg-primary)]" {...props} />
    );
  },
  h1(props: ComponentPropsWithoutRef<"h1">) {
    return <h1 className="mt-4 mb-2 text-base font-semibold text-[var(--fg-primary)]" {...props} />;
  },
  h2(props: ComponentPropsWithoutRef<"h2">) {
    return <h2 className="mt-3 mb-1.5 text-sm font-semibold text-[var(--fg-primary)]" {...props} />;
  },
  h3(props: ComponentPropsWithoutRef<"h3">) {
    return <h3 className="mt-2.5 mb-1 text-sm font-medium text-[var(--fg-primary)]" {...props} />;
  },
  ul(props: ComponentPropsWithoutRef<"ul">) {
    return <ul className="mb-2.5 list-disc pl-5 space-y-1 text-sm" {...props} />;
  },
  ol(props: ComponentPropsWithoutRef<"ol">) {
    return <ol className="mb-2.5 list-decimal pl-5 space-y-1 text-sm" {...props} />;
  },
  blockquote(props: ComponentPropsWithoutRef<"blockquote">) {
    return (
      <blockquote
        className="my-2 border-l-2 border-[var(--border-strong)] pl-3 text-sm text-[var(--fg-secondary)]"
        {...props}
      />
    );
  },
  pre(props: ComponentPropsWithoutRef<"pre">) {
    return (
      <pre
        className="my-2.5 overflow-x-auto rounded-[var(--radius-sm)] border border-[var(--border-default)] bg-[var(--surface-subtle)] p-3 font-mono text-xs leading-relaxed text-[var(--fg-primary)]"
        {...props}
      />
    );
  },
  code(props: ComponentPropsWithoutRef<"code">) {
    const { className, children, ...rest } = props;
    const isBlock = Boolean(className?.includes("language-"));
    if (isBlock) {
      return (
        <code className={className} {...rest}>
          {children}
        </code>
      );
    }
    return (
      <code
        className="rounded-[var(--radius-xs)] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] px-1 py-0.5 font-mono text-xs text-[var(--fg-primary)]"
        {...rest}
      >
        {children}
      </code>
    );
  },
  table(props: ComponentPropsWithoutRef<"table">) {
    return (
      <div className="my-2.5 overflow-x-auto">
        <table className="w-full border-collapse text-xs font-mono" {...props} />
      </div>
    );
  },
  th(props: ComponentPropsWithoutRef<"th">) {
    return (
      <th
        className="border border-[var(--border-default)] bg-[var(--surface-subtle)] px-2.5 py-1.5 text-left font-semibold text-[var(--fg-primary)]"
        {...props}
      />
    );
  },
  td(props: ComponentPropsWithoutRef<"td">) {
    return (
      <td
        className="border border-[var(--border-subtle)] px-2.5 py-1.5 text-[var(--fg-secondary)]"
        {...props}
      />
    );
  },
  a(props: ComponentPropsWithoutRef<"a">) {
    return (
      <a
        className="underline underline-offset-2 text-[var(--fg-primary)] hover:opacity-75"
        target="_blank"
        rel="noreferrer"
        {...props}
      />
    );
  },
};

/** Monochrome GFM Markdown renderer for assistant chat turns. */
export function ChatMarkdown({ content }: { content: string }) {
  return (
    <div className="min-w-0 break-words">
      <Markdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
        {content}
      </Markdown>
    </div>
  );
}

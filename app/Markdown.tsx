// Replies as markdown, through Streamdown: the renderer in shadcn's AI Elements (their MessageResponse is this, memoized),
// made for text still being written (an unclosed fence or ** renders as if closed; finished blocks are memoized, so
// they don't re-render as tokens come). Model output is untrusted: it builds React elements, never innerHTML,
// sanitizes the HTML it allows, and keeps safe link protocols; images are dropped here too, as an <img> would fetch
// from wherever the model says. Links open in a new tab (rel=noreferrer, which implies noopener).
import { Streamdown } from "streamdown";
import { cn } from "cn";

const CONTROLS = { table: false, code: { copy: true, download: false }, mermaid: false };
const LINKS = { enabled: false }; // no "open this link?" modal: the link is shown on hover, and opens in a new tab
const NO_IMAGES = ["img"];
const MARK = { animation: "mark", duration: 900, stagger: 0 }; // new words come in amber and settle (globals.css)
// the reply's serif, a line between blocks as plain text had; lists hang their markers; table columns are fixed, so
// rows written later can't resize the ones above; code and tables at full height (the log scrolls, not they); code always
// laid out (not content-visibility: auto, whose guessed size would shift the log when an old one scrolls into view)
const STYLE = cn(
  "space-y-7 [&_h1]:text-[26px] [&_h1]:leading-[1.3] [&_h2]:text-[22px] [&_h2]:leading-[1.35] [&_h3]:text-lg [&_h4]:text-lg",
  "[&_ol]:list-outside [&_ol]:ps-[1.6em] [&_ul]:list-outside [&_ul]:ps-[1.3em] [&_li]:marker:text-muted-foreground",
  "[&_table]:table-fixed [&_th]:whitespace-normal [&_[data-sd-animate]]:rounded-[2px]",
  "[&_[data-streamdown=code-block]]:bg-card [&_[data-streamdown=code-block]]:[content-visibility:visible]!",
  "[&>*:last-child]:after:animate-blink [&>*:last-child]:after:text-muted-foreground",
);

/** A reply; live: still being written (the cursor at its end, new words marked) */
export function Markdown({ text, live, className }: { text: string; live?: boolean; className?: string }) {
  return (
    <Streamdown
      isAnimating={live}
      caret="block"
      animated={MARK}
      controls={CONTROLS}
      linkSafety={LINKS}
      disallowedElements={NO_IMAGES}
      lineNumbers={false}
      codeBlockMaxHeight={0}
      tableMaxHeight={0}
      className={cn(STYLE, className)}
    >
      {text}
    </Streamdown>
  );
}

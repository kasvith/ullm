// Chat prompt from the model's own Jinja template (as transformers' apply_chat_template renders it).
// @huggingface/jinja provides the template globals (raise_exception, strftime_now, ...).
import { Template } from "@huggingface/jinja";
import type { Meta } from "./host.ts";

const special = (x: unknown) => (typeof x === "string" ? x : ((x as { content?: string })?.content ?? "")); // a token, or its AddedToken form

export type Message = { role: "system" | "user" | "assistant"; content: string };

/** messages => prompt string, or null for models without a template (base models) */
export function chatTemplate(meta: Meta): ((messages: Message[]) => string) | null {
  const tc = meta["tokenizer_config.json"] || {};
  let tpl = meta.chat_template || tc.chat_template;
  if (Array.isArray(tpl)) tpl = (tpl.find((t) => t.name === "default") ?? tpl[0]).template;
  if (!tpl) return null;
  const t = new Template(tpl);
  return (messages) =>
    t.render({
      messages,
      add_generation_prompt: true,
      bos_token: special(tc.bos_token),
      eos_token: special(tc.eos_token),
    });
}

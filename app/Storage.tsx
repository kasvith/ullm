import { useEffect, useState } from "react";
import { cachedBytes, uncache } from "../host/host.ts";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";

const gb = (bytes: number) => `${(bytes / 1e9).toFixed(bytes < 1e9 ? 2 : 1)} GB`;

// The models this browser keeps (host.ts caches what it downloads), each with a Delete; what the site uses in all; and
// Clear all. A Delete asks first, in place. onClear: the reply settings go back to their defaults too
export function Storage({
  open,
  onOpenChange,
  onChange,
  onClear,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onChange: () => void;
  onClear: () => void;
}) {
  const [models, setModels] = useState<{ id: string; bytes: number }[]>([]);
  const [used, setUsed] = useState<StorageEstimate>();
  const [ask, setAsk] = useState<string | null>(null); // the model whose Delete asks to confirm; "*": Clear all
  const refresh = () =>
    Promise.all([cachedBytes(), navigator.storage?.estimate()]).then(([m, e]) => {
      setModels(m.toSorted((a, b) => b.bytes - a.bytes));
      setUsed(e);
    });
  // oxlint-disable-next-line react/exhaustive-effect-dependencies -- on each open
  useEffect(() => void (open && refresh()), [open]);

  async function drop(id?: string) {
    await uncache(id);
    if (!id) onClear();
    onChange();
    setAsk(null);
    await refresh();
  }

  const all = models.reduce((a, m) => a + m.bytes, 0);
  return (
    <Dialog open={open} onOpenChange={(o) => (setAsk(null), onOpenChange(o))}>
      {/* held at the top, so a confirmation that opens below moves nothing above it */}
      <DialogContent className="top-[12vh] translate-y-0 gap-5 rounded-[14px] font-mono text-xs sm:max-w-[560px]">
        <DialogTitle className="font-serif text-xl">Models in this browser</DialogTitle>
        <DialogDescription className="text-xs leading-relaxed">
          A model downloads once, then loads from here. At 8 or 4 bits only those weights stay, smaller than the
          download: other weights download it again. Delete one to free its space: it downloads again the next time you
          load it. The model on your GPU keeps working until you load another.
        </DialogDescription>
        <ul className="-mx-2 flex min-w-0 flex-col">
          {models.map((m) => (
            <li key={m.id} className="flex h-11 items-center gap-3 rounded-lg px-2 hover:bg-secondary/50">
              <span className="min-w-0 flex-1 truncate">{m.id}</span>
              <span className="text-muted-foreground">{gb(m.bytes)}</span>
              {ask === m.id ? (
                // Keep where Delete was: a double click keeps
                <>
                  <Button size="sm" variant="destructive" onClick={() => drop(m.id)}>
                    Delete
                  </Button>
                  <Button size="sm" variant="ghost" onClick={() => setAsk(null)}>
                    Keep
                  </Button>
                </>
              ) : (
                <Button size="sm" variant="outline" disabled={!!ask} onClick={() => setAsk(m.id)}>
                  Delete
                </Button>
              )}
            </li>
          ))}
          {!models.length && <li className="px-2 py-3 text-muted-foreground">None yet.</li>}
        </ul>
        <p className="text-muted-foreground">
          {used
            ? `ullm uses ${gb(used.usage ?? 0)} in this browser, of ${gb(used.quota ?? 0)} it may use.`
            : "This browser doesn't say how much ullm uses."}
        </p>
        {ask === "*" ? (
          <div className="flex flex-col gap-3 rounded-lg border border-destructive/50 p-4">
            <p className="leading-relaxed">
              Clear all frees {gb(all)}. Every model downloads again the next time it loads, and the reply settings go
              back to their defaults. The app itself stays, so it still opens offline.
            </p>
            <div className="flex justify-end gap-2">
              <Button size="sm" variant="ghost" onClick={() => setAsk(null)}>
                Keep
              </Button>
              <Button size="sm" variant="destructive" onClick={() => drop()}>
                Clear all
              </Button>
            </div>
          </div>
        ) : (
          <Button variant="outline" className="self-end" disabled={!!ask} onClick={() => setAsk("*")}>
            Clear all
          </Button>
        )}
      </DialogContent>
    </Dialog>
  );
}

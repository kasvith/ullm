// shadcn's: below 768px wide (a phone), the sidebar is a sheet. Read from the media query, kept in step with it.
import { useSyncExternalStore } from "react";

const query = () => matchMedia("(max-width: 767px)");

export function useIsMobile() {
  return useSyncExternalStore(
    (changed) => {
      const q = query();
      q.addEventListener("change", changed);
      return () => q.removeEventListener("change", changed);
    },
    () => query().matches,
  );
}

// Only the read side is shared or cached. Writes and pasted keys never enter these maps.
import type { BrainsDetail, ModelsResult, Result } from "./types.ts";

type Ask = (cmd: string, body?: Record<string, unknown>) => Promise<Result>;

export function asDetail(reply: Result): BrainsDetail | null {
  const d = reply as unknown as BrainsDetail;
  if (!Array.isArray(d.catalog) || !Array.isArray(d.custom) || !d.keys || !d.roles ||
      !d.voice || !d.cloud_eyes || !d.daily_budgets?.value || !d.store) return null;
  return d;
}

export class KeyReads {
  private detailRequest: Promise<Result> | null = null;
  private readonly lists = new Map<string, Promise<ModelsResult | null>>();
  private readonly refresh = new Set<string>();
  private snapshot = new Map<string, string>();

  reset() {
    this.detailRequest = null;
    this.lists.clear();
    this.refresh.clear();
    this.snapshot.clear();
  }

  invalidate(provider: string) {
    this.lists.delete(provider);
    this.refresh.add(provider);
    this.snapshot.delete(provider);
  }

  /** A CLI edit can update a key or endpoint without a save in this window.
   * Compare only the public metadata in brains_detail, ignoring reachability. */
  sync(d: BrainsDetail): string[] {
    const next = new Map<string, string>();
    for (const p of [...d.catalog, ...d.custom]) {
      next.set(p.id, JSON.stringify([d.keys[p.id], { ...p, reachable: undefined }]));
    }
    const changed = [...this.snapshot.keys()].filter((p) => this.snapshot.get(p) !== next.get(p));
    for (const pid of changed) this.invalidate(pid);
    this.snapshot = next;
    return changed;
  }

  async detail(ask: Ask): Promise<Result | null> {
    const request = this.detailRequest = ask("brains_get");
    const result = await request;
    if (this.detailRequest !== request) return null;
    this.detailRequest = null;
    return result;
  }

  models(ask: Ask, provider: string, fresh = false): Promise<ModelsResult | null> {
    const existing = this.lists.get(provider);
    if (existing && !fresh) return existing;
    const request = ask("models_list", { provider, refresh: fresh || this.refresh.has(provider) }).then((result) => {
      if (this.lists.get(provider) !== request) return null;
      const list = result as unknown as ModelsResult;
      const valid = list.provider === provider && Array.isArray(list.models) && !!list.defaults;
      // The core may return fallback options with a failed lookup. Show them, but allow retries.
      if (!valid || !list.ok) this.lists.delete(provider);
      else this.refresh.delete(provider);
      return valid ? list : null;
    });
    this.lists.set(provider, request);
    return request;
  }
}

// A lesson visual: loads its part of the course on first use and keeps a reserved box while it loads.
import { Component, type ReactNode, Suspense } from "react";
import { tr } from "../lib/i18n.ts";
import { vizComponent } from "../viz/index.ts";

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? <p className="viz viz-failed">{tr("This figure could not be shown. Reload the page to try again.", "Gambar ini tidak bisa ditampilkan. Muat ulang halaman untuk mencoba lagi.")}</p> : this.props.children;
  }
}

export default function Viz({ name, params }: { name: string; params: Record<string, string> }) {
  const C = vizComponent(name);
  if (!C) return <p className="viz viz-failed">{tr("Unknown figure", "Gambar tidak dikenal")}: {name}</p>;
  return (
    <Boundary>
      <Suspense fallback={<div className="viz viz-loading" aria-hidden="true" />}>
        <C {...params} />
      </Suspense>
    </Boundary>
  );
}

// A lesson visual: loads its part of the course on first use and keeps a reserved box while it loads.
import { Component, type ReactNode, Suspense } from "react";
import { vizComponent } from "../viz/index.ts";

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? <p className="viz viz-failed">This figure could not be shown. Reload the page to try again.</p> : this.props.children;
  }
}

export default function Viz({ name, params }: { name: string; params: Record<string, string> }) {
  const C = vizComponent(name);
  if (!C) return <p className="viz viz-failed">Unknown figure: {name}</p>;
  return (
    <Boundary>
      <Suspense fallback={<div className="viz viz-loading" aria-hidden="true" />}>
        <C {...params} />
      </Suspense>
    </Boundary>
  );
}

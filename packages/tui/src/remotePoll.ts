/**
 * Remote-mode status polling for the TUI. Nothing else probes the remote
 * server here, and Home reads its state, so each tick probes and repaints.
 *
 * A probe can outlive the UI: quitting clears the timer, but a request already
 * in flight still settles afterwards. Its repaint must not touch a destroyed
 * renderer, so {@link RemotePoller.stop} turns every later callback into a no-op.
 */
export interface RemotePoller {
  /** Probe (remote mode only) and repaint once the probe settles, unless stopped. */
  poll(): void;
  /** No further probes or repaints, including for probes already in flight. */
  stop(): void;
}

export function createRemotePoller(options: {
  isRemote: () => boolean;
  refresh: () => Promise<void>;
  repaint: () => void;
}): RemotePoller {
  let stopped = false;
  return {
    poll() {
      if (stopped || !options.isRemote()) {
        return;
      }
      void options
        .refresh()
        .catch(() => undefined)
        .then(() => {
          if (!stopped) {
            options.repaint();
          }
        });
    },
    stop() {
      stopped = true;
    },
  };
}

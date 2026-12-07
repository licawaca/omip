import { useEffect, useRef } from "react";
import { omipClient } from "../api/client";

// 监听底层连接切换（如重启或异常重连），自动刷新工作台队列与任务历史，避免强杀重启外路径不同步。
export function useWorkspaceSession(onReconnected: () => void | Promise<void>) {
  const cbRef = useRef(onReconnected);
  cbRef.current = onReconnected;
  const lastConnSigRef = useRef<string | null>(null);

  useEffect(() => {
    const unsub = omipClient.onConnectionChange((conn) => {
      const sig = `${conn.port}:${conn.token}`;
      if (lastConnSigRef.current === null) {
        lastConnSigRef.current = sig;
        return;
      }
      if (sig !== lastConnSigRef.current) {
        lastConnSigRef.current = sig;
        void cbRef.current();
      }
    });
    return unsub;
  }, []);
}

import React, { useState } from "react";
import { X, ShieldAlert, KeyRound, CheckCircle2, ExternalLink } from "lucide-react";
import { Button, Badge, Card } from "./ui";
import { omipClient } from "../api/client";
import type { MuScriptorStatus, MuScriptorTestResult } from "../types/api";

export interface MuScriptorWizardModalProps {
  open: boolean;
  status: MuScriptorStatus | null;
  onClose: () => void;
  onSuccessDownload: () => void;
  onRefreshStatus: () => Promise<void>;
}

export const MuScriptorWizardModal: React.FC<MuScriptorWizardModalProps> = ({
  open,
  status,
  onClose,
  onSuccessDownload,
  onRefreshStatus,
}) => {
  const [step, setStep] = useState<1 | 2 | 3 | 4>(1);
  const [agreedLicense, setAgreedLicense] = useState(false);
  const [tokenInput, setTokenInput] = useState("");
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testResult, setTestResult] = useState<MuScriptorTestResult | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  if (!open) return null;

  const handleSaveAndTest = async (): Promise<boolean> => {
    setErrMsg(null);
    const trimmed = tokenInput.trim();
    if (!trimmed && !status?.has_token) {
      setErrMsg("请输入以 hf_ 开头的 Hugging Face Read Token");
      return false;
    }
    setSaving(true);
    try {
      if (trimmed) {
        await omipClient.saveMuScriptorToken(trimmed);
        await onRefreshStatus();
      }
      setTesting(true);
      const res = await omipClient.testMuScriptorToken(trimmed || undefined);
      setTestResult(res);
      return true;
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "保存或测试失败");
      return false;
    } finally {
      setSaving(false);
      setTesting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label="MuScriptor Medium 密钥配置向导"
    >
      <Card className="ojo-modal-enter w-full max-w-xl bg-surface shadow-modal border-line overflow-hidden">
        <div className="px-5 py-3.5 border-b border-line flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <KeyRound className="w-4 h-4 text-primary" />
            <h3 className="text-[16px] font-semibold text-ink-primary">
              MuScriptor Medium 配置向导（4 步）
            </h3>
            <Badge tone="warning">CC BY-NC 4.0 仅非商用</Badge>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="h-7 w-7 rounded-[6px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary flex items-center justify-center"
            aria-label="关闭向导"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Stepper bar */}
        <div className="px-5 py-2.5 border-b border-line bg-canvas flex items-center gap-2 text-[12px]">
          {[
            { id: 1, title: "1. 许可协议" },
            { id: 2, title: "2. 申请 Read Token" },
            { id: 3, title: "3. 安全录入密钥" },
            { id: 4, title: "4. 连通性校验" },
          ].map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => setStep(s.id as 1 | 2 | 3 | 4)}
              className={[
                "px-2.5 py-1 rounded-[6px] font-medium transition-colors",
                step === s.id
                  ? "bg-primary/15 text-primary border border-primary/40"
                  : "text-ink-secondary hover:text-ink-primary",
              ].join(" ")}
            >
              {s.title}
            </button>
          ))}
        </div>

        <div className="p-5 space-y-4 text-[14px]">
          {step === 1 && (
            <div className="space-y-3">
              <div className="rounded-[8px] border border-status-warning/40 bg-status-warning/10 p-3.5 flex items-start gap-2.5">
                <ShieldAlert className="w-5 h-5 text-status-warning shrink-0 mt-0.5" />
                <div className="space-y-1 text-[13px] text-ink-primary leading-relaxed">
                  <div className="font-semibold">非商用授权提示（CC BY-NC 4.0）</div>
                  <p className="text-ink-secondary">
                    Kyutai & Mirelo 发布的 MuScriptor Medium（307M 参数，约 1.2 GB）托管于 Hugging Face 受限仓库{" "}
                    <code className="font-mono text-ink-primary">{status?.repo_id ?? "MuScriptor/muscriptor-medium"}</code>
                    ，权重受 <strong>CC BY-NC 4.0（非商业用途）</strong> 协议约束，需使用您本人的 Hugging Face 账号同意仓库协议后下载。
                  </p>
                </div>
              </div>
              <label className="flex items-center gap-2.5 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={agreedLicense}
                  onChange={(e) => setAgreedLicense(e.target.checked)}
                  className="h-4 w-4 accent-primary rounded"
                />
                <span className="text-ink-primary">
                  我已阅读并承诺仅在个人学习与非商业场景下使用 MuScriptor 权重
                </span>
              </label>
              <div className="flex justify-end gap-2 pt-2">
                <Button variant="outline" onClick={onClose}>
                  取消
                </Button>
                <Button disabled={!agreedLicense} onClick={() => setStep(2)}>
                  下一步：申请 Token
                </Button>
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="space-y-3 text-[13px] text-ink-secondary leading-relaxed">
              <ol className="list-decimal list-inside space-y-2 text-ink-primary">
                <li>
                  在浏览器登录{" "}
                  <button
                    type="button"
                    onClick={() =>
                      void omipClient.openExternalUrl(
                        `https://huggingface.co/${status?.repo_id ?? "MuScriptor/muscriptor-medium"}`
                      )
                    }
                    className="text-primary underline hover:text-primary-hover inline-flex items-center gap-1 cursor-pointer"
                  >
                    MuScriptor 仓库页 <ExternalLink className="w-3 h-3" />
                  </button>
                  ，点击页面上的 <strong>Agree and access repository</strong> 同意协议。
                </li>
                <li>
                  打开{" "}
                  <button
                    type="button"
                    onClick={() =>
                      void omipClient.openExternalUrl("https://huggingface.co/settings/tokens")
                    }
                    className="text-primary underline hover:text-primary-hover inline-flex items-center gap-1 cursor-pointer"
                  >
                    Hugging Face Access Tokens 页 <ExternalLink className="w-3 h-3" />
                  </button>
                  ，点击 <strong>Create new token</strong>。
                </li>
                <li>
                  Token 类型选择 <strong>Read（只读）</strong> 即可，复制以{" "}
                  <code className="font-mono text-ink-primary">hf_</code> 开头的完整令牌。
                </li>
              </ol>
              <div className="flex justify-between pt-2">
                <Button variant="outline" onClick={() => setStep(1)}>
                  上一步
                </Button>
                <Button onClick={() => setStep(3)}>下一步：填入 Token</Button>
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="space-y-3">
              <p className="text-[13px] text-ink-secondary">
                密钥将通过 Windows DPAPI（<code className="font-mono">CryptProtectData</code>）绑定当前系统账户加密保存，绝不以明文写入{" "}
                <code className="font-mono">settings.json</code> 或日志。
              </p>
              {status?.has_token && (
                <div className="rounded-[6px] border border-status-success/40 bg-status-success/10 px-3 py-2 text-[13px] text-status-success flex items-center justify-between">
                  <span>当前已加密保存有效 Token（直接测试可留空输入框）</span>
                  <button
                    type="button"
                    onClick={async () => {
                      await omipClient.deleteMuScriptorToken();
                      await onRefreshStatus();
                    }}
                    className="underline text-[12px]"
                  >
                    清除旧密钥
                  </button>
                </div>
              )}
              <label className="block space-y-1.5">
                <span className="text-[13px] font-medium text-ink-primary">Hugging Face Read Token</span>
                <input
                  type="password"
                  value={tokenInput}
                  onChange={(e) => setTokenInput(e.target.value)}
                  placeholder="hf_********************************"
                  className="w-full h-9 rounded-[6px] border border-line bg-canvas px-3 font-mono text-[13px] text-ink-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
                />
              </label>
              {errMsg && <div className="text-[13px] text-status-error">{errMsg}</div>}
              <div className="flex justify-between pt-2">
                <Button variant="outline" onClick={() => setStep(2)}>
                  上一步
                </Button>
                <Button
                  feedback={saving || testing ? "loading" : "idle"}
                  onClick={async () => {
                    const ok = await handleSaveAndTest();
                    if (ok) setStep(4);
                  }}
                >
                  保存并测试连通性
                </Button>
              </div>
            </div>
          )}

          {step === 4 && (
            <div className="space-y-3">
              {testing ? (
                <div className="py-6 text-center text-ink-secondary">
                  正在测试仓库连通性（镜像异常时自动回落官方源）...
                </div>
              ) : testResult ? (
                <div
                  className={[
                    "rounded-[8px] border p-3.5 space-y-1.5",
                    testResult.ok
                      ? "border-status-success/50 bg-status-success/10"
                      : "border-status-error/50 bg-status-error/10",
                  ].join(" ")}
                >
                  <div className="flex items-center gap-2 font-medium text-ink-primary">
                    {testResult.ok ? (
                      <CheckCircle2 className="w-4 h-4 text-status-success" />
                    ) : (
                      <ShieldAlert className="w-4 h-4 text-status-error" />
                    )}
                    <span>{testResult.ok ? "鉴权与仓库访问验证通过" : `连接失败 (HTTP ${testResult.code})`}</span>
                  </div>
                  <p className="text-[13px] text-ink-secondary">{testResult.message}</p>
                  {testResult.endpoint && (
                    <div className="text-[12px] font-mono text-ink-disabled truncate">
                      节点: {testResult.endpoint}
                    </div>
                  )}
                </div>
              ) : (
                <div className="text-[13px] text-ink-secondary">点击下方按钮进行连通性检测。</div>
              )}

              {errMsg && <div className="text-[13px] text-status-error">{errMsg}</div>}

              <div className="flex justify-between pt-2">
                <Button variant="outline" onClick={() => setStep(3)}>
                  重新录入 Token
                </Button>
                <div className="flex items-center gap-2">
                  <Button
                    variant="outline"
                    feedback={testing ? "loading" : "idle"}
                    onClick={() => void handleSaveAndTest()}
                  >
                    重新测试
                  </Button>
                  <Button
                    variant="primary"
                    disabled={!status?.has_token && !testResult?.ok}
                    onClick={() => {
                      onSuccessDownload();
                      onClose();
                    }}
                  >
                    立即下载权重
                  </Button>
                </div>
              </div>
            </div>
          )}
        </div>
      </Card>
    </div>
  );
};

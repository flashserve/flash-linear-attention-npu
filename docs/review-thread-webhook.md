# 让 Code Owner 门禁随行评的解决和重新打开自动刷新

管理员只需配置一次。开发者和 Code Owner 仍在 GitHub 的 Files changed 页面处理行评。
GitHub 把 [pull_request_review_thread](https://docs.github.com/en/webhooks/webhook-events-and-payloads#pull_request_review_thread)
作为 Webhook 事件投递。[Actions 触发事件](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows)
不含这个事件，直接在工作流中声明它无法接收点击。

接收器校验 GitHub 签名和仓库，针对开放 PR 中由 `github-actions[bot]` 发起的讨论，
在 `resolved` 和 `unresolved` 时只传 PR 编号给 `main` 的
[`codeowner-approval.yml`](../.github/workflows/codeowner-approval.yml)。
工作流重新读取检视记录、当前解决人、审批和目标分支 CODEOWNERS。
接收器没有决定通过与否的权限，也不调用模型或 NPU CI。

## 1. 准备两项独立的密钥

| Cloudflare Secret 名称 | 获取方式 | 存放位置 |
| --- | --- | --- |
| `WEBHOOK_SECRET` | 用密码管理器随机生成至少 32 字节的密钥，例如 64 个随机十六进制字符 | Worker 和 GitHub 仓库 Webhook 的 Secret 填相同值 |
| `DISPATCH_TOKEN` | 使用有仓库写权限的维护账号创建专用 GitHub 令牌 | 仅存入 Worker 的 Secret |

进入 [GitHub 细粒度令牌页面](https://github.com/settings/personal-access-tokens/new)，选择有期限的令牌，
Resource owner 选 `flashserve`，Repository access 选 Only select repositories，只选
`flash-linear-attention-npu`。Repository permissions 中仅添加 **Actions → Read and write**，
保留默认 Metadata 读取权限。组织要求审批时，等令牌获批再联调。
[工作流调度接口](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event)
要求 Actions 写权限，这项权限覆盖该仓库其他 Actions 操作，请限制 Worker 管理权限并在到期前轮换。
不要把令牌放进 URL、代码、GitHub Webhook 的 Secret 或日志。

## 2. 创建公网 HTTPS 接收地址

以下以 Cloudflare Workers 为例。GitHub 将把订阅事件的完整请求体发送给接收服务，可能包含代码片段、
评论和参与者信息。请使用团队认可的账号和服务，关闭请求正文记录，勿使用公开的临时转发站。

1. 从已审核的版本下载 [review_thread_webhook.mjs](../.github/scripts/review_thread_webhook.mjs)
   到独立空目录。无需上传整个仓库。安装 Node.js 24 后，在该目录执行以下命令，
   按提示登录团队 Cloudflare 账号并启用 `workers.dev` 子域名。

   ```sh
   npx wrangler@4 login
   npx wrangler@4 deploy review_thread_webhook.mjs --name fla-review-thread --compatibility-date 2026-01-01
   ```

2. 打开 [Cloudflare 控制台](https://dash.cloudflare.com/)，进入 **Workers & Pages → fla-review-thread → Settings → Variables and Secrets**。
   点 **Add**，类型选 **Secret**，分别添加上表两项并部署。首次部署但未配齐密钥时，接收器拒绝处理请求。
3. 在 **Settings → Domains & Routes** 复制生产域名。在域名末尾加上固定路径 `/github/review-thread`。
   如果控制台显示 `fla-review-thread.example.workers.dev`，下方就是对应的 Payload URL。
   把 `example` 换成控制台实际分配的子域名。仅允许 GitHub 能直接 POST 的 HTTPS 地址，避免登录页和跳转。

   ```text
   https://fla-review-thread.example.workers.dev/github/review-thread
   ```

参考 [Wrangler 部署](https://developers.cloudflare.com/workers/wrangler/commands/workers/#deploy)、
[Workers 密钥](https://developers.cloudflare.com/workers/configuration/secrets/) 和
[workers.dev 域名](https://developers.cloudflare.com/workers/configuration/routing/workers-dev/)。

## 3. 在主仓订阅事件

进入 [FLA Settings → Webhooks](https://github.com/flashserve/flash-linear-attention-npu/settings/hooks)，点击 **Add webhook**。

| 字段 | 填写内容 |
| --- | --- |
| Payload URL | 第 2 步得到的完整 HTTPS 地址，路径末尾不要多加斜杠 |
| Content type | `application/json` |
| Secret | 与 `WEBHOOK_SECRET` 相同的值 |
| SSL verification | Enable SSL verification |
| Which events | 选择 Let me select individual events，取消 Pushes，只选 **Pull request review threads** |
| Active | 勾选 |

保存后在 **Recent Deliveries** 展开 `ping`，应收到 HTTP 200 和 `pong`。
这一步验证地址和签名，调度令牌需通过真实行评验证。
接收器使用 [X-Hub-Signature-256](https://docs.github.com/en/webhooks/using-webhooks/validating-webhook-deliveries)
校验原始请求体，不采信请求中的解决人或审批结论。

## 4. 在测试 PR 验收

在有机器人行评的开放测试 PR 上操作。每次操作后，依次核对投递、[Code Owner Approval 运行记录](https://github.com/flashserve/flash-linear-attention-npu/actions/workflows/codeowner-approval.yml)
和最新提交的 `Code Owner Approval / 2 designated reviewers` 状态。不要在工作流完成前依据旧状态合入。

| 操作 | 预期结果 |
| --- | --- |
| 非全仓 Code Owner 的 PR 作者点 Resolve conversation | 收到 `resolved`，门禁仍为 `pending`，提示解决人不符合要求 |
| 重新打开该讨论 | 收到 `unresolved`，未解决数量增加，门禁保持或恢复 `pending` |
| 全仓 Code Owner 确认并解决 | 重新核对所有行评。仍有其他行评、处于草稿或审批不足时继续等待 |
| 非草稿、全部行评经全仓负责人解决、两名指定负责人已批准 | 该检查变为 `success`，其他合入条件照常执行 |
| 成功后重新打开任意一条机器人行评 | 复查后恢复 `pending` |

收到 202 表示 GitHub 已接受调度。工作流异步运行，连续点击可能读取同一个最新状态。
重复投递不会替人解决讨论。状态与描述未变时，查看 Actions 日志即可，无需新增相同状态。

## 5. 排障和回退

| 现象 | 检查项 |
| --- | --- |
| 没有投递 | 核对主仓、Active、事件名。普通回复和提交 review 与解决讨论是不同事件 |
| 204 | 事件被忽略，例如真人发起的讨论或 PR 已关闭 |
| 400 / 401 / 403 | 分别检查请求结构、两端签名密钥、接收器固定仓库名 |
| 404 / 405 / 415 | 检查路径、POST 方法和 JSON 类型。浏览器地址栏使用 GET，不能验证 Webhook |
| 413 / 503 | 请求体超过 2 MiB 或 Worker 未配齐两项密钥 |
| 502 | 检查返回的 GitHub 状态码、令牌有效期和组织审批、Actions 写权限、工作流文件和目标分支是否存在 |
| 202 但结果未变 | 查看对应工作流日志、最新提交、实际解决人和剩余审批。检查是否解决了人工行评 |

GitHub [不会自动重投失败的 Webhook](https://docs.github.com/en/webhooks/using-webhooks/handling-failed-webhook-deliveries)。
修复后可在 Recent Deliveries 中点 Redeliver。现有每小时定时复查和 `/commit-solved` 命令保留。
停用时先取消 Webhook 的 Active，再撤销专用令牌并删除 Worker。无需移除分支保护。

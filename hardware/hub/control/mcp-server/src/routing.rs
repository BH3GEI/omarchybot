use std::sync::Arc;

use eyre::Context;
use rmcp::model::{ClientJsonRpcMessage, ClientRequest, JsonRpcResponse, JsonRpcVersion2_0};
use salvo::prelude::*;
use tokio::sync::mpsc;

use crate::{AppResult, McpServer, ServerEvent};

pub fn root(
    endpoint: Option<String>,
    mcp_server: Arc<McpServer>,
    server_events_tx: mpsc::Sender<ServerEvent>,
) -> Router {
    Router::with_hoop(affix_state::inject(mcp_server).inject(server_events_tx)).push(
        if let Some(endpoint) = endpoint {
            Router::with_path(endpoint)
        } else {
            Router::new()
        }
        .post(handle_post)
        .get(handle_get)
        .delete(handle_delete),
    )
}

/// hub-control: streamable-HTTP clients may open a GET SSE stream; this server has no
/// server-initiated messages, so answer 405 as the MCP spec allows.
#[handler]
async fn handle_get(res: &mut Response) {
    res.status_code(StatusCode::METHOD_NOT_ALLOWED);
}

#[handler]
async fn handle_delete(res: &mut Response) {
    res.render(Text::Plain("DELETE method is not supported"));
}

/// hub-control: refuse browser-originated requests (an Origin header not in `allowed_origins`)
/// and anything that is not `application/json`: a web page reaching the tunnelled loopback port
/// must not be able to call robot tools with a CORS "simple request".
fn refuse(req: &Request) -> Option<(StatusCode, String)> {
    if let Some(origin) = req.headers().get("origin").and_then(|v| v.to_str().ok()) {
        if !crate::config::get().allowed_origins.iter().any(|o| o == origin) {
            return Some((StatusCode::FORBIDDEN, format!("origin {origin} not allowed")));
        }
    }
    let ct = req
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !ct.to_ascii_lowercase().starts_with("application/json") {
        return Some((
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "content-type must be application/json".into(),
        ));
    }
    None
}

#[handler]
async fn handle_post(req: &mut Request, depot: &mut Depot, res: &mut Response) -> AppResult<()> {
    if let Some((code, msg)) = refuse(req) {
        tracing::warn!("refused request: {msg}");
        res.status_code(code);
        res.render(Text::Plain(msg));
        return Ok(());
    }
    let server_events_tx = depot
        .obtain::<mpsc::Sender<ServerEvent>>()
        .expect("server_events_tx must be exists");
    let mcp_server = depot
        .obtain::<Arc<McpServer>>()
        .expect("mcp server must be exists");

    let rpc_message = match serde_json::from_slice::<ClientJsonRpcMessage>(req.payload().await?)
        .context("failed to parse JSON-RPC body")
    {
        Ok(m) => m,
        Err(e) => {
            res.status_code(StatusCode::BAD_REQUEST);
            res.render(Json(serde_json::json!({
                "jsonrpc": "2.0", "id": null,
                "error": {"code": -32700, "message": format!("{e:#}")}
            })));
            return Ok(());
        }
    };
    match rpc_message {
        ClientJsonRpcMessage::Request(rpc_request) => {
            let id = rpc_request.id.clone();
            let is_call = matches!(rpc_request.request, ClientRequest::CallToolRequest(_));
            // hub-control: upstream unwrap()ed here (a panic per bad request)
            match mcp_server.handle_request(rpc_request, server_events_tx).await {
                Ok(result) => res.render(Json(JsonRpcResponse {
                    jsonrpc: JsonRpcVersion2_0,
                    id,
                    result,
                })),
                // a failed tool call is a tool result with isError, so the LLM sees the reason
                Err(e) if is_call => res.render(Json(serde_json::json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": {"content": [{"type": "text", "text": format!("{e:#}")}], "isError": true}
                }))),
                Err(e) => res.render(Json(serde_json::json!({
                    "jsonrpc": "2.0", "id": id,
                    "error": {"code": -32601, "message": format!("{e:#}")}
                }))),
            }
        }
        ClientJsonRpcMessage::Notification(_)
        | ClientJsonRpcMessage::Response(_)
        | ClientJsonRpcMessage::Error(_) => {
            res.status_code(StatusCode::ACCEPTED);
        }
    }
    Ok(())
}

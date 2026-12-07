use std::sync::Arc;

use futures::channel::oneshot;
use rmcp::model::{
    CallToolRequest, CallToolResult, EmptyResult, Implementation, InitializeResult,
    ListToolsResult, ProtocolVersion, ServerCapabilities, ServerResult, Tool,
};
use rmcp::model::{ClientRequest, JsonRpcRequest};
use serde::Deserialize;
use tokio::sync::mpsc;

use crate::{Config, ServerEvent};

#[derive(Debug)]
pub struct McpServer {
    tools: Vec<McpTool>,
    server_info: Implementation,
    instructions: Option<String>,
    tool_timeout: std::time::Duration,
}

#[derive(Deserialize, Debug)]
pub struct McpTool {
    pub output: String,
    #[serde(flatten)]
    pub inner: Tool,
}

impl McpServer {
    pub fn new(config: &Config) -> Self {
        let mut tools = Vec::new();
        for tool_config in &config.mcp_tools {
            let tool = Tool {
                name: tool_config.name.clone().into(),
                description: tool_config.description.clone().map(|s| s.into()),
                input_schema: Arc::new(tool_config.input_schema.schema()),
                output_schema: tool_config
                    .output_schema
                    .as_ref()
                    .map(|s| Arc::new(s.schema())),
                annotations: tool_config.annotations.clone(),
                icons: tool_config.icons.clone(),
                title: tool_config.title.clone(),
                meta: tool_config.meta.clone(),
            };
            tools.push(McpTool {
                inner: tool,
                output: tool_config.output.clone(),
            });
        }
        Self {
            tools,
            server_info: Implementation {
                name: config.name.clone(),
                version: config.version.clone(),
                icons: config.icons.clone(),
                title: config.title.clone(),
                website_url: config.website.clone(),
            },
            instructions: config.instructions.clone(),
            tool_timeout: std::time::Duration::from_secs_f64(config.tool_timeout_s.unwrap_or(60.0)),
        }
    }

    // pub fn tools(&self) -> Vec<&Tool> {
    //     self.tools.iter().map(|t| &t.inner).collect()
    // }

    // pub fn server_info(&self) -> &Implementation {
    //     &self.server_info
    // }

    pub async fn handle_ping(&self) -> eyre::Result<EmptyResult> {
        Ok(EmptyResult {})
    }
    pub async fn handle_initialize(&self) -> eyre::Result<InitializeResult> {
        Ok(InitializeResult {
            protocol_version: ProtocolVersion::V_2025_03_26,
            server_info: self.server_info.clone(),
            capabilities: ServerCapabilities {
                tools: Some(Default::default()),
                ..Default::default()
            },
            instructions: self.instructions.clone(),
        })
    }
    pub async fn handle_tools_list(&self) -> eyre::Result<ListToolsResult> {
        Ok(ListToolsResult {
            tools: self.tools.iter().map(|t| t.inner.clone()).collect(),
            next_cursor: None,
            meta: None,
        })
    }

    pub async fn handle_tools_call(
        &self,
        request: CallToolRequest,
        request_tx: &mpsc::Sender<ServerEvent>,
    ) -> eyre::Result<CallToolResult> {
        let (tx, rx) = oneshot::channel();

        let tool = self
            .tools
            .iter()
            .find(|t| t.inner.name == request.params.name)
            .ok_or_else(|| eyre::eyre!("Tool not found: {}", request.params.name))?;
        request_tx
            .send(ServerEvent::CallNode {
                output: tool.output.clone(),
                data: serde_json::to_string(&request.params).unwrap(),
                reply: tx,
            })
            .await?;

        // hub-control: bounded wait; the late reply (if any) is dropped by the main loop
        let data: String = tokio::time::timeout(self.tool_timeout, rx)
            .await
            .map_err(|_| eyre::eyre!("tool `{}` timed out after {:?}", request.params.name, self.tool_timeout))??;
        serde_json::from_str(&data)
            .map_err(|e| eyre::eyre!("Failed to parse call tool result: {e}"))
    }

    pub async fn handle_request(
        &self,
        rpc_request: JsonRpcRequest<ClientRequest>,
        server_events_tx: &mpsc::Sender<ServerEvent>,
    ) -> eyre::Result<ServerResult> {
        match rpc_request.request {
            ClientRequest::PingRequest(_request) => {
                self.handle_ping().await.map(ServerResult::EmptyResult)
            }
            ClientRequest::InitializeRequest(_request) => self
                .handle_initialize()
                .await
                .map(ServerResult::InitializeResult),
            ClientRequest::ListToolsRequest(_request) => self
                .handle_tools_list()
                .await
                .map(ServerResult::ListToolsResult),
            ClientRequest::CallToolRequest(request) => self
                .handle_tools_call(request, server_events_tx)
                .await
                .map(ServerResult::CallToolResult),
            method => Err(eyre::eyre!("unexpected method: {:#?}", method)),
        }
    }
}

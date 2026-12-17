// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct OpenAI HTTP. Read the model for routing and streaming mode for request
//! metrics. Forward both bodies unchanged.

use dynamo_model_card::endpoint_type::EndpointType;
use std::{collections::HashMap, sync::Arc};

use axum::{
    Router,
    body::Body,
    extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State},
    http::{Method, StatusCode},
    response::Response,
    routing::post,
};
use dynamo_backend_common::experimental::frames::{
    Frame, FrameKind,
    http::{self, RequestHead},
};
use dynamo_http_server::request::get_body_limit;
use dynamo_metrics::request::{Endpoint, ErrorType};
use dynamo_model_card::model_type::ModelType;
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, RequestStream};
use futures::{StreamExt, stream};

use super::{
    RouteDoc, StopGeneration,
    openai::{self, ErrorMessage, ErrorResponse},
    service_v2::State as Service,
    websocket::native,
};

#[derive(Clone)]
struct Route {
    service: Arc<Service>,
    path: &'static str,
    model_type: ModelType,
    endpoint: Endpoint,
}

pub(super) fn mount(
    routes: &mut HashMap<EndpointType, (Vec<RouteDoc>, Router)>,
    service: &Arc<Service>,
    chat_path: Option<String>,
    completion_path: Option<String>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !service.media_rejection().enabled(),
        "The OpenAI relay cannot enforce media rejection"
    );
    let route = |path: &'static str, alias: Option<String>, model_type, endpoint| {
        let local = alias.as_deref().unwrap_or(path);
        let router = Router::new()
            .route(local, post(forward))
            .layer(DefaultBodyLimit::max(get_body_limit()))
            .with_state(Route {
                service: service.clone(),
                path,
                model_type,
                endpoint,
            });
        (vec![RouteDoc::new(Method::POST, local)], router)
    };
    routes.insert(
        EndpointType::Chat,
        route(
            "/v1/chat/completions",
            chat_path,
            ModelType::Chat,
            Endpoint::ChatCompletions,
        ),
    );
    routes.insert(
        EndpointType::Completion,
        route(
            "/v1/completions",
            completion_path,
            ModelType::Completions,
            Endpoint::Completions,
        ),
    );
    let (mut docs, http) = route(
        "/v1/audio/speech",
        None,
        ModelType::Audios,
        Endpoint::Audios,
    );
    let (stream_docs, ws) = native::router(
        service.clone(),
        ModelType::Audios,
        "/v1/audio/speech/stream",
    );
    docs.extend(stream_docs);
    routes.insert(EndpointType::Audios, (docs, http.merge(ws)));
    routes.insert(
        EndpointType::Realtime,
        native::router(service.clone(), ModelType::Realtime, "/v1/realtime"),
    );
    routes.insert(
        EndpointType::Transcriptions,
        route(
            "/v1/audio/transcriptions",
            None,
            ModelType::Transcriptions,
            Endpoint::Transcriptions,
        ),
    );
    Ok(())
}

#[derive(Default, serde::Deserialize)]
struct Metadata {
    model: Option<String>,
    stream: Option<bool>,
}

async fn transcription_metadata(request: Request) -> Result<Metadata, ErrorResponse> {
    let mut form = Multipart::from_request(request, &())
        .await
        .map_err(ErrorMessage::bad_request)?;
    let mut metadata = Metadata::default();
    while let Some(field) = form.next_field().await.map_err(ErrorMessage::bad_request)? {
        match field.name() {
            Some("model") if metadata.model.is_none() => {
                metadata.model = Some(field.text().await.map_err(ErrorMessage::bad_request)?);
            }
            Some("model") => return Err(ErrorMessage::bad_request("duplicate model field")),
            Some("stream") => {
                metadata.stream = Some(
                    field
                        .text()
                        .await
                        .map_err(ErrorMessage::bad_request)?
                        .eq_ignore_ascii_case("true"),
                );
            }
            _ => {}
        }
    }
    Ok(metadata)
}

async fn forward(State(route): State<Route>, request: Request) -> Result<Response, ErrorResponse> {
    let state = route.service;
    openai::check_ready(&state)?;
    let (mut parts, body) = request.into_parts();
    let headers = std::mem::take(&mut parts.headers);
    let query = parts.uri.query().map(str::to_owned);
    let (metadata, body) = if route.model_type == ModelType::Transcriptions {
        let body = openai::read_request_body(body).await?;
        if let Some(value) = headers.get("content-type") {
            parts.headers.insert("content-type", value.clone());
        }
        let form = Request::from_parts(parts, Body::from(body.clone()));
        (transcription_metadata(form).await?, body)
    } else {
        let body = openai::read_json_request_body(&headers, body).await?;
        let metadata = serde_json::from_slice(&body).map_err(ErrorMessage::bad_request)?;
        (metadata, body)
    };

    let (model, engine) = state
        .manager()
        .select_http_frame_engine(metadata.model.as_deref(), route.model_type)
        .map_err(|error| ErrorMessage::from_model_error(&error))?;
    openai::check_model_serving_ready(&state, &model)?;
    let id = openai::get_or_create_request_id(&headers);
    let mut guard = state.metrics_clone().create_inflight_guard(
        state.manager().metric_model_for(&model),
        route.endpoint,
        metadata.stream.unwrap_or(false) || route.model_type == ModelType::Audios,
        &id,
    );
    let queue = state.metrics_clone().create_http_queue_guard(&model);
    let mut upstream = vec![("x-request-id".into(), id.clone())];
    for key in ["content-type", "accept", "openai-beta"] {
        if let Some(value) = headers.get(key).and_then(|v| v.to_str().ok()) {
            upstream.push((key.into(), value.into()));
        }
    }
    let head = RequestHead {
        model,
        method: "POST".into(),
        path: route.path.into(),
        query,
        websocket: false,
        headers: upstream,
    };
    let frames = RequestStream::new(Box::pin(stream::iter([Frame::binary(body)])));
    let input = openai::context_from_headers(frames, id, &headers)?;
    let stop = StopGeneration(input.context());
    let (reply, mut out) = http::call(&engine, head, input)
        .await
        .map_err(|err| ErrorMessage::from_anyhow(err, "OpenAI request failed"))?;
    drop(queue);
    let invalid = || ErrorMessage::internal_server_error("Invalid OpenAI response head");
    let status = StatusCode::from_u16(reply.status).map_err(|_| invalid())?;
    let mut response = Response::builder().status(status);
    for (name, value) in reply.headers {
        response = response.header(name, value);
    }
    guard.mark_error(if status.is_success() {
        ErrorType::Cancelled
    } else {
        openai::classify_error_for_metrics(status)
    });
    let data = async_stream::stream! {
        let _stop = stop;
        while let Some(item) = out.next().await {
            let Ok(Some(Frame { kind: FrameKind::Binary, data, .. })) = item.0.into_data() else {
                guard.mark_error(ErrorType::Internal);
                yield Err(std::io::Error::other("OpenAI response interrupted"));
                return;
            };
            yield Ok(data);
        }
        if status.is_success() {
            guard.mark_ok();
        }
    };
    response
        .body(Body::from_stream(data))
        .map_err(|_| invalid())
}

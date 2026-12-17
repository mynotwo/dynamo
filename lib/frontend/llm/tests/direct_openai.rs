// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct OpenAI requests through the shipped plugin, discovery, router and HTTP service.
//! Only the upstream OpenAI servers are simulated.

use std::{sync::Arc, time::Duration};

use axum::{
    Json, Router,
    body::Body,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use dynamo_backend_common::{
    direct::{DirectEngineOptions, DirectEngineSpec, serve_direct_engines_with_shutdown_drain},
    plugins::{
        EngineHost, EngineParameters,
        host::{self, EnginePluginRegistryHostExt},
    },
};
use dynamo_discovery::ModelWatcher;
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_metrics::request::Metrics;
use dynamo_model_card::{
    endpoint_type::EndpointType, frontend_config::FrontendApiConfig, router_config::RouterConfig,
};
use dynamo_runtime::{
    DistributedRuntime, Runtime, distributed::DistributedConfig, namespace::NamespaceFilter,
};
use serde_json::json;
use tokio::{sync::Notify, time::timeout};

#[path = "common/ports.rs"]
mod ports;

async fn with_frontend<const N: usize>(replicas: [Router; N], test: impl AsyncFnOnce(u16)) {
    const NS: &str = "direct-openai";
    timeout(Duration::from_secs(15), async {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let mut specs = Vec::new();
        for app in replicas {
            let (listener, port) = ports::bind_random_port().await;
            specs.push(DirectEngineSpec {
                url: format!("http://127.0.0.1:{port}"),
            });
            let app = app.route(
                "/v1/models",
                get(|| async { Json(json!({"data": [{"id":"speech"}]})) }),
            );
            let shutdown = drt.primary_token();
            tokio::spawn(async move {
                axum::serve(listener, app)
                    .with_graceful_shutdown(shutdown.cancelled_owned())
                    .await
                    .unwrap();
            });
        }
        let plugin = dynamo_engine_plugins::default_registry()
            .resolve(EngineHost::Direct, "openai", &EngineParameters::empty())
            .unwrap();
        let factory = host::direct_engine_factory(
            plugin,
            DirectEngineOptions {
                namespace: NS.into(),
                model_path: None,
            },
        );
        serve_direct_engines_with_shutdown_drain(&drt, specs, factory, Duration::ZERO)
            .await
            .unwrap();

        let (listener, port) = ports::bind_random_port().await;
        let mut config = FrontendApiConfig::default();
        config.enable_openai_relay();
        let service = HttpService::builder()
            .port(port)
            .frontend_api_config(config)
            .build()
            .unwrap();
        for endpoint in [
            EndpointType::Chat,
            EndpointType::Completion,
            EndpointType::Audios,
            EndpointType::Transcriptions,
        ] {
            service.enable_model_endpoint(endpoint, true).unwrap();
        }
        let manager = service.state().manager_clone();
        let watcher = Arc::new(ModelWatcher::new(
            drt.clone(),
            manager.clone(),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        ));
        let filter = NamespaceFilter::Exact(NS.into());
        let models = drt
            .discovery()
            .list_and_watch(filter.model_query(), Some(drt.primary_token()))
            .await
            .unwrap();
        tokio::spawn(watcher.watch(models, filter));
        let server = service
            .spawn_with_listener(drt.primary_token(), listener)
            .await;
        while !service.state().is_ready()
            || manager
                .get_committed_model("speech")
                .is_none_or(|model| model.total_workers() != N)
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let model = manager.get_committed_model("speech").unwrap();
        let types = model.engine_model_types();
        assert!(types.supports_chat() && types.supports_completions());
        assert!(types.supports_audios() && types.supports_transcriptions());
        assert!(!model.has_chat_engine());
        assert!(!model.has_realtime_engine());
        assert_eq!(manager.list_chat_completions_models(), ["speech"]);
        test(port).await;
        drt.shutdown();
        server.await.unwrap().unwrap();
    })
    .await
    .expect("direct OpenAI test timed out");
}

#[tokio::test]
async fn preserves_unary_json_and_routes_each_request_to_one_replica() {
    const CHAT: &str = r#"{ "model":"speech", "stream":false, "vendor_flag":42,
        "messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]}"#;
    let replicas = ["one", "two"].map(|id| {
        Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, body: String| async move {
                assert_eq!(body, CHAT);
                assert!(!headers.contains_key("authorization"));
                assert_eq!(headers["openai-beta"], "preview");
                (
                    [("content-type", "application/json")],
                    format!(r#"{{ "vendor_replica": "{id}" }}"#),
                )
            }),
        )
    });
    with_frontend(replicas, async |port| {
        let client = reqwest::Client::new();
        let ready = client
            .get(format!("http://127.0.0.1:{port}/v1/models/speech/ready"))
            .send()
            .await
            .unwrap();
        assert_eq!(ready.status(), StatusCode::OK);
        let mut results = Vec::new();
        for _ in 0..2 {
            let response = client
                .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
                .bearer_auth("client-only")
                .header("content-type", "application/json")
                .header("openai-beta", "preview")
                .body(CHAT)
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            results.push(response.text().await.unwrap());
        }
        results.sort();
        assert_eq!(
            results,
            [
                r#"{ "vendor_replica": "one" }"#,
                r#"{ "vendor_replica": "two" }"#
            ]
        );
    })
    .await;
}

#[tokio::test]
async fn streams_native_events_unchanged_and_counts_the_request() {
    const FIRST: &str = "event: custom\ndata: {\"extra\":true}\n\n";
    const LAST: &str =
        "data: {\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n";
    let release = Arc::new(Notify::new());
    let gate = release.clone();
    let upstream = Router::new().route(
        "/v1/completions",
        post(move || async move {
            let stream = async_stream::stream! {
                yield Ok::<_, std::io::Error>(FIRST);
                gate.notified().await;
                yield Ok(LAST);
            };
            (
                [("content-type", "text/event-stream")],
                Body::from_stream(stream),
            )
        }),
    );
    with_frontend([upstream], async |port| {
        let mut response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/completions"))
            .json(&json!({
                "model": "speech",
                "prompt": "hello",
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let mut first = Vec::new();
        while first.len() < FIRST.len() {
            first.extend_from_slice(&response.chunk().await.unwrap().unwrap());
        }
        assert_eq!(first, FIRST.as_bytes());
        release.notify_one();
        assert_eq!(response.text().await.unwrap(), LAST);
        let metrics = reqwest::get(format!("http://127.0.0.1:{port}/metrics"))
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(metrics.contains(
            r#"requests_total{endpoint="completions",error_type="",model="speech",request_type="stream",status="success"} 1"#,
        ));
        assert!(!metrics.contains("input_tokens_total{model=\"speech\"} 4\n"));
        assert!(!metrics.contains("output_tokens_total{model=\"speech\"} 2\n"));
    })
    .await;
}

#[tokio::test]
async fn speech_streams_pcm_before_upstream_finishes() {
    let release = Arc::new(Notify::new());
    let gate = release.clone();
    let upstream = Router::new().route(
        "/v1/audio/speech",
        post(move || async move {
            let stream = async_stream::stream! {
                yield Ok::<_, std::io::Error>(&b"\x00\x01"[..]);
                gate.notified().await;
                yield Ok(&b"\xff\xfe"[..]);
            };
            ([("content-type", "audio/pcm")], Body::from_stream(stream))
        }),
    );
    with_frontend([upstream], async |port| {
        let mut response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/audio/speech"))
            .json(&json!({"model":"speech","input":"hello","response_format":"pcm"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        assert_eq!(response.headers()["content-type"], "audio/pcm");
        let mut first = Vec::new();
        while first.len() < 2 {
            first.extend_from_slice(&response.chunk().await.unwrap().unwrap());
        }
        assert_eq!(first, b"\x00\x01");
        release.notify_one();
        assert_eq!(response.bytes().await.unwrap().as_ref(), b"\xff\xfe");
    })
    .await;
}

#[tokio::test]
async fn transcription_preserves_multipart_audio_and_streaming() {
    const TYPE: &str = "multipart/form-data; boundary=example";
    const FORM: &[u8] = b"--example\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n\x00\xff\r\n\
        --example\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nspeech\r\n--example\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--example--\r\n";
    let upstream = Router::new().route(
        "/v1/audio/transcriptions",
        post(|headers: HeaderMap, body: axum::body::Bytes| async move {
            assert_eq!(headers["content-type"], TYPE);
            assert_eq!(body.as_ref(), FORM);
            ([("content-type", "text/event-stream")], "data: hello\n\n")
        }),
    );
    with_frontend([upstream], async |port| {
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/audio/transcriptions"))
            .header("content-type", TYPE)
            .body(FORM)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.text().await.unwrap(), "data: hello\n\n");
    })
    .await;
}

#[tokio::test]
async fn rejects_invalid_routing_metadata_locally() {
    let upstream = Router::new().fallback(|| async { StatusCode::IM_A_TEAPOT });
    with_frontend([upstream], async |port| {
        let client = reqwest::Client::new();
        for (body, expected) in [
            ("{", StatusCode::BAD_REQUEST),
            (r#"{"model":42}"#, StatusCode::BAD_REQUEST),
            (r#"{"model":"unregistered"}"#, StatusCode::NOT_FOUND),
        ] {
            let response = client
                .post(format!("http://127.0.0.1:{port}/v1/audio/speech"))
                .header("content-type", "application/json")
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), expected);
        }
    })
    .await;
}

#[tokio::test]
async fn forwards_an_unsupported_chat_route_error_from_the_server() {
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::NOT_FOUND, "chat unavailable for this model") }),
    );
    with_frontend([upstream], async |port| {
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .json(&json!({"model":"speech","messages":[]}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            response.text().await.unwrap(),
            "chat unavailable for this model"
        );
    })
    .await;
}

#[tokio::test]
async fn preserves_upstream_validation_errors() {
    let upstream = Router::new().route(
        "/v1/audio/speech",
        post(|| async {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                [("retry-after", "4")],
                Json(json!({"error":{"message":"invalid voice"}})),
            )
        }),
    );
    with_frontend([upstream], async |port| {
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/audio/speech"))
            .json(&json!({"model":"speech","input":"hello","voice":"unknown"}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(response.headers()["retry-after"], "4");
        assert_eq!(
            response.json::<serde_json::Value>().await.unwrap(),
            json!({"error":{"message":"invalid voice"}})
        );
    })
    .await;
}

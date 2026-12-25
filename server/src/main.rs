use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto::Builder as ServerBuilder;
use hyper_util::service::TowerToHyperService;
use poshanai_server::{build_router, AppState};
use tokio::net::TcpListener;
use tokio::sync::watch;

fn resolve_artifacts_dir() -> PathBuf {
    if let Ok(val) = std::env::var("POSHAN_ARTIFACTS_DIR") {
        let p = PathBuf::from(val);
        if p.exists() {
            return p;
        }
    }
    let local = Path::new("artifacts");
    if local.exists() {
        return local.to_path_buf();
    }
    let parent = Path::new("../artifacts");
    if parent.exists() {
        return parent.to_path_buf();
    }
    local.to_path_buf()
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = async {
        #[cfg(windows)]
        {
            if let Ok(mut sig) = tokio::signal::windows::ctrl_break() {
                sig.recv().await;
            } else {
                std::future::pending::<()>().await;
            }
        }
        #[cfg(not(windows))]
        std::future::pending::<()>().await;
    };

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[tokio::main]
async fn main() {
    let artifacts_dir = resolve_artifacts_dir();
    let expected_key = std::env::var("POSHAN_API_KEY_SHA256").ok();

    let state = AppState::load_from_artifacts(&artifacts_dir, expected_key.as_deref())
        .unwrap_or_else(|e| {
            eprintln!("Fatal startup error loading {}: {e}", artifacts_dir.display());
            std::process::exit(1);
        });

    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8000);
    let addr = SocketAddr::from(([0, 0, 0, 0], port));

    let listener = match TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed to bind TCP listener on {addr}: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "PoshanAI Rust server listening on http://{addr} (artifacts={})",
        artifacts_dir.display()
    );

    let router = build_router(state);
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

    tokio::spawn(async move {
        shutdown_signal().await;
        println!("Shutdown signal received, draining connections...");
        let _ = shutdown_tx.send(true);
    });

    let mut active_tasks = tokio::task::JoinSet::new();

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                break;
            }
            accepted = listener.accept() => {
                let (stream, _peer) = match accepted {
                    Ok(conn) => conn,
                    Err(_) => continue,
                };
                let service = TowerToHyperService::new(router.clone());
                let mut rx = shutdown_rx.clone();
                active_tasks.spawn(async move {
                    let io = TokioIo::new(stream);
                    let mut builder = ServerBuilder::new(TokioExecutor::new());
                    builder
                        .http1()
                        .timer(TokioTimer::new())
                        .header_read_timeout(Duration::from_secs(5));
                    let conn = builder.serve_connection(io, service);
                    tokio::pin!(conn);
                    tokio::select! {
                        _ = conn.as_mut() => {},
                        _ = rx.changed() => {
                            conn.as_mut().graceful_shutdown();
                            let _ = tokio::time::timeout(Duration::from_secs(5), conn).await;
                        }
                    }
                });
            }
        }
        // Reap finished connection tasks so active_tasks never accumulates unboundedly
        while active_tasks.try_join_next().is_some() {}
    }

    while active_tasks.join_next().await.is_some() {}
    println!("PoshanAI Rust server stopped cleanly.");
}

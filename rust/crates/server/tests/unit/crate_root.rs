use euhedral_inference_settings::{ByteSize, ModelSettings};

use super::*;

#[test]
fn the_listener_binds_the_configured_address_only() -> io::Result<()> {
    let host = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let bound = listen(bind(host, 0)?)?.local_addr()?;
    assert_eq!(bound.ip(), host);
    assert_ne!(bound.port(), 0);
    Ok(())
}

#[test]
fn a_stream_buffer_below_the_least_is_refused_before_the_backend_starts() -> Result<(), String> {
    let mut settings = Settings::with_model(ModelSettings::default());
    settings.server.host = IpAddr::V4(Ipv4Addr::LOCALHOST);
    settings.server.port = 0;
    let below = ByteSize::parse("1KiB")?;
    settings.server.requests.max_stream_buffer = Auto::Value(below);
    let code = serve(
        &settings,
        |_| panic!("the backend started with a stream buffer the server refuses"),
        |_| panic!("the server listened with a stream buffer it refuses"),
    );
    assert_eq!(code, EXIT_START_FAILED);
    Ok(())
}

#[test]
fn a_host_that_cannot_be_bound_is_an_error_not_a_fallback() {
    // 192.0.2.0/24 is reserved for documentation: no interface owns it.
    let unowned = IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1));
    assert!(bind(unowned, 0).is_err());
}

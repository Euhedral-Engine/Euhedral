use euhedral_net::Piece;

use super::*;

fn accept(text: &str) -> HeaderValue {
    HeaderValue::from_bytes(text.as_bytes()).expect("a header value")
}

#[test]
fn a_path_resolves_to_its_route_by_method() {
    assert_eq!(resolve(&Method::Get, "/health"), Resolution::Found(Route::Health));
    assert_eq!(resolve(&Method::Head, "/v1/models"), Resolution::Found(Route::Models));
    assert_eq!(
        resolve(&Method::Get, "/v1/models/m"),
        Resolution::Found(Route::Model("m".into()))
    );
    assert_eq!(
        resolve(&Method::Post, "/v1/messages/count_tokens"),
        Resolution::Found(Route::CountTokens)
    );
    assert_eq!(
        resolve(&Method::Post, "/v1/responses"),
        Resolution::Found(Route::Responses)
    );
    assert_eq!(resolve(&Method::Post, "/v1/models"), Resolution::MethodNotAllowed);
    assert_eq!(resolve(&Method::Head, "/v1/messages"), Resolution::MethodNotAllowed);
    assert_eq!(resolve(&Method::Get, "/v1/models/"), Resolution::NotFound);
    assert_eq!(resolve(&Method::Get, "/v1/models/a/b"), Resolution::NotFound);
    assert_eq!(resolve(&Method::Put, "/nothing"), Resolution::NotFound);
    assert_eq!(resolve(&Method::Post, "/nothing"), Resolution::NotFound);
    assert_eq!(resolve(&Method::Options, "/nothing"), Resolution::NotFound);
    assert_eq!(resolve(&Method::Get, "/v1/%6Dodels"), Resolution::Found(Route::Models));
    assert_eq!(
        resolve(&Method::Options, "/v1/models"),
        Resolution::Options("GET,HEAD,OPTIONS")
    );
    assert_eq!(
        resolve(&Method::Options, "/v1/responses"),
        Resolution::Options("POST,OPTIONS")
    );
    assert_eq!(
        resolve(&Method::Other("FOO".into()), "/health"),
        Resolution::MethodNotAllowed
    );
}

#[test]
fn percent_escapes_are_decoded_and_bad_ones_kept() {
    assert_eq!(percent_decode("a%20b"), "a b");
    assert_eq!(percent_decode("%e2%82%ac"), "\u{20ac}");
    assert_eq!(percent_decode("100%"), "100%");
    assert_eq!(percent_decode("%zz"), "%zz");
}

#[test]
fn media_types_are_read_with_their_parameters_and_wildcards() {
    let shown = |text: &str| media_type(text).map(|media| media.shown);
    assert_eq!(
        shown("Text/Plain; charset=UTF-8").as_deref(),
        Some("text/plain;charset=UTF-8")
    );
    assert_eq!(shown("application/json").as_deref(), Some("application/json"));
    assert_eq!(shown("*/*").as_deref(), Some("*/*"));
    assert_eq!(shown("garbage"), None);
    assert_eq!(shown("a/b;c").as_deref(), Some("a/b"));
    assert_eq!(shown("/b"), None);
}

/// Whether `Accept: header` (none: no header) lets a route that produces `produces` answer.
fn allows(header: Option<&str>, produces: &[&str]) -> Result<bool, String> {
    let mut request = RequestHead::new(Method::Get, Piece::from_static(b"/"));
    if let Some(header) = header {
        request.headers.push(KnownHeader::Accept, accept(header));
    }
    match refuse_accept(&request, produces) {
        None => Ok(true),
        Some(error) if error.status == 406 && error.message.starts_with("Acceptable") => Ok(false),
        Some(error) => Err(error.message),
    }
}

#[test]
fn an_accept_header_is_read_as_clients_write_it() {
    let json = [JSON];
    let family = MODEL_TYPES;
    let unreadable = Err("Could not parse Accept header.".to_owned());
    type Case<'a> = (Option<&'a str>, &'a [&'a str], Result<bool, String>);
    let table: [Case; 28] = [
        (None, &json, Ok(true)),
        (Some(""), &json, Ok(true)),
        (Some(" , "), &json, Ok(true)),
        (Some("*/*"), &json, Ok(true)),
        (Some("*"), &json, Ok(true)),
        (Some("*; q=.2"), &json, Ok(true)),
        (Some("application/*"), &json, Ok(true)),
        (Some("application/json"), &json, Ok(true)),
        (Some("APPLICATION/JSON;charset=utf-8"), &json, Ok(true)),
        (Some("text/plain"), &json, Ok(false)),
        (Some("text/*"), &json, Ok(false)),
        (Some("text/html, application/json;q=0.5"), &json, Ok(true)),
        (Some("application/*+json"), &json, Ok(true)),
        (Some("application/vnd.x+json"), &json, Ok(false)),
        (Some("application/vnd.x+json"), &family, Ok(true)),
        (Some("application/*+xml"), &family, Ok(false)),
        (Some("text/plain"), &family, Ok(false)),
        (Some("text/plain, nonsense"), &json, unreadable.clone()),
        (Some("nonsense"), &json, unreadable.clone()),
        (Some("*/json"), &json, unreadable.clone()),
        (Some("application/"), &json, unreadable.clone()),
        (Some("text/plain;q=2"), &json, unreadable.clone()),
        (Some("text/plain;q=abc"), &json, unreadable.clone()),
        (Some("text/plain;a="), &json, unreadable.clone()),
        (Some("text/plain;a=b c"), &json, unreadable.clone()),
        (Some("text/plain;ignored, application/json"), &json, Ok(true)),
        (Some("text/plain;note=\"a,b;c\", application/json"), &json, Ok(true)),
        (Some("application/js on"), &json, unreadable),
    ];
    for (header, produces, expected) in table {
        assert_eq!(allows(header, produces), expected, "Accept: {header:?}");
    }
}

#[test]
fn several_accept_lines_are_one_list() {
    let mut request = RequestHead::new(Method::Get, Piece::from_static(b"/"));
    request.headers.push(KnownHeader::Accept, accept("text/plain"));
    request.headers.push(KnownHeader::Accept, accept("application/json"));
    assert!(refuse_accept(&request, &[JSON]).is_none());
}

#[test]
fn a_media_type_is_printed_with_its_parameters_as_written() {
    let shown = |text: &str| media_type(text).map(|media| media.shown);
    assert_eq!(shown("a/b;c=d;e").as_deref(), Some("a/b;c=d"));
    assert_eq!(shown("a/b;X=1;x=2").as_deref(), Some("a/b;x=2"));
    assert_eq!(shown("a/b;q=\"0.5\"").as_deref(), Some("a/b;q=\"0.5\""));
    assert_eq!(shown("*").as_deref(), Some("*/*"));
}

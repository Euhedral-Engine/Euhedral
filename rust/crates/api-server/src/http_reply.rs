//! The JSON replies of the API: a status and a body become a response head and its body, and an error becomes the
//! reply of the surface that was addressed.

use euhedral_inference_api_protocol::{ApiError, Surface};
use euhedral_net::{HeaderValue, KnownHeader, Piece, PieceChain, ResponseHead};

const JSON: &str = "application/json";

/// A response head and the whole body that goes with it.
#[derive(Debug)]
pub struct Reply {
    pub head: ResponseHead,
    pub body: PieceChain,
}

/// A response head with `status` that carries `content_type`.
pub fn head_of(status: u16, content_type: &'static str) -> ResponseHead {
    let mut head = ResponseHead::new(status);
    if let Ok(value) = HeaderValue::from_static(content_type) {
        head.headers.push(KnownHeader::ContentType, value);
    }
    head
}

/// The reply with `status`, `content_type` and `body`.
pub fn reply(status: u16, content_type: &'static str, body: Vec<u8>) -> Reply {
    Reply {
        head: head_of(status, content_type),
        body: PieceChain::single(Piece::from(body)),
    }
}

/// The JSON reply with `status`.
pub fn json(status: u16, body: Vec<u8>) -> Reply {
    reply(status, JSON, body)
}

/// The reply that carries `error` in the format of `surface`.
pub fn error_reply(error: &ApiError, surface: Surface) -> Reply {
    json(error.status_on(surface), error.body(surface))
}

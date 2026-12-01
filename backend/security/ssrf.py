from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple
from urllib.parse import urlparse


class SSRFValidationError(ValueError):
    """Raised when a user-supplied URL fails SSRF safety checks."""


_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "instance-data",
}

_BLOCKED_NETWORKS: Tuple[ipaddress._BaseNetwork, ...] = (
    ipaddress.ip_network("0.0.0.0/8"),          # Current network (RFC 1122)
    ipaddress.ip_network("10.0.0.0/8"),         # Private RFC 1918
    ipaddress.ip_network("100.64.0.0/10"),      # Carrier-grade NAT / cloud metadata ranges
    ipaddress.ip_network("127.0.0.0/8"),        # IPv4 loopback
    ipaddress.ip_network("169.254.0.0/16"),     # IPv4 link-local & cloud IMDS (169.254.169.254)
    ipaddress.ip_network("172.16.0.0/12"),      # Private RFC 1918
    ipaddress.ip_network("192.0.0.0/24"),       # IETF protocol assignments
    ipaddress.ip_network("192.0.2.0/24"),       # TEST-NET-1
    ipaddress.ip_network("192.168.0.0/16"),     # Private RFC 1918
    ipaddress.ip_network("198.18.0.0/15"),      # Benchmark testing
    ipaddress.ip_network("198.51.100.0/24"),    # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),     # TEST-NET-3
    ipaddress.ip_network("224.0.0.0/4"),        # Multicast
    ipaddress.ip_network("240.0.0.0/4"),        # Reserved / broadcast
    ipaddress.ip_network("::/128"),             # Unspecified IPv6
    ipaddress.ip_network("::1/128"),            # IPv6 loopback
    ipaddress.ip_network("::ffff:0:0/96"),      # IPv4-mapped IPv6
    ipaddress.ip_network("64:ff9b::/96"),       # NAT64
    ipaddress.ip_network("100::/64"),           # Discard-only IPv6
    ipaddress.ip_network("2001:db8::/32"),      # IPv6 documentation
    ipaddress.ip_network("fc00::/7"),           # IPv6 unique local address (ULA)
    ipaddress.ip_network("fe80::/10"),          # IPv6 link-local
    ipaddress.ip_network("ff00::/8"),           # IPv6 multicast
)


@dataclass(frozen=True)
class SSRFPolicy:
    allowed_schemes: Tuple[str, ...] = ("http", "https")
    allowed_ports: Tuple[int, ...] = (80, 443, 8000, 8080, 11434)
    allowed_hosts: Tuple[str, ...] = ()
    allow_dns_resolution: bool = True
    dns_timeout_seconds: float = 3.0


def _is_blocked_ip(ip_str: str) -> bool:
    # Strip IPv6 zone index if present (e.g., fe80::1%eth0)
    clean_ip = ip_str.split("%", 1)[0].strip()
    addr = ipaddress.ip_address(clean_ip)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return True
    return any(addr in net for net in _BLOCKED_NETWORKS)


def _resolve_host_ips(hostname: str, port: int, timeout: float) -> List[str]:
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(timeout)
    try:
        infos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise SSRFValidationError(f"Unable to resolve hostname '{hostname}': {exc}") from exc
    finally:
        socket.setdefaulttimeout(old_timeout)

    resolved: List[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and len(sockaddr) >= 1:
            ip_val = str(sockaddr[0])
            if ip_val not in resolved:
                resolved.append(ip_val)
    if not resolved:
        raise SSRFValidationError(f"No IP addresses resolved for hostname '{hostname}'.")
    return resolved


def validate_url_for_ssrf(
    url: str,
    policy: Optional[SSRFPolicy] = None,
    extra_blocked_hosts: Optional[Iterable[str]] = None,
) -> Tuple[str, List[str]]:
    """
    Validate a user-configured scraping or model endpoint URL against SSRF vectors.

    Returns:
        (normalized_url, resolved_public_ips)
    Raises:
        SSRFValidationError: If the URL is malformed, uses an unsafe scheme/port/host,
            or resolves to a private, loopback, link-local, or reserved IP.
    """
    if not isinstance(url, str) or not url.strip():
        raise SSRFValidationError("URL must be a non-empty string.")

    cfg = policy or SSRFPolicy()
    cleaned_url = url.strip()
    parsed = urlparse(cleaned_url)

    scheme = (parsed.scheme or "").lower()
    if scheme not in cfg.allowed_schemes:
        raise SSRFValidationError(
            f"Scheme '{scheme or '<none>'}' is not allowed. Allowed schemes: {cfg.allowed_schemes}."
        )

    if parsed.username is not None or parsed.password is not None:
        raise SSRFValidationError("Credentials in URLs are not permitted.")

    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        raise SSRFValidationError("URL must contain a valid hostname.")

    blocked_hosts = set(_BLOCKED_HOSTNAMES)
    if extra_blocked_hosts:
        blocked_hosts.update(h.strip().rstrip(".").lower() for h in extra_blocked_hosts if h)

    if hostname in blocked_hosts or hostname.endswith(".localhost") or hostname.endswith(".local"):
        raise SSRFValidationError(f"Access to blocked hostname '{hostname}' is forbidden.")

    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise SSRFValidationError(f"Invalid port in URL '{cleaned_url}'.") from exc

    if port not in cfg.allowed_ports:
        raise SSRFValidationError(
            f"Port {port} is not allowed. Allowed ports: {cfg.allowed_ports}."
        )

    allowed_hosts_set = {h.strip().rstrip(".").lower() for h in cfg.allowed_hosts if h}
    if allowed_hosts_set and hostname not in allowed_hosts_set:
        raise SSRFValidationError(f"Hostname '{hostname}' is not in the allowed host list.")

    # Direct IP literal check
    try:
        ipaddress.ip_address(hostname)
        if _is_blocked_ip(hostname):
            raise SSRFValidationError(f"Literal IP '{hostname}' falls in a restricted range.")
        return cleaned_url, [hostname]
    except ValueError:
        pass

    if not cfg.allow_dns_resolution:
        return cleaned_url, []

    resolved_ips = _resolve_host_ips(hostname, port, cfg.dns_timeout_seconds)
    for ip_str in resolved_ips:
        if _is_blocked_ip(ip_str):
            raise SSRFValidationError(
                f"Hostname '{hostname}' resolved to restricted IP '{ip_str}'."
            )

    return cleaned_url, resolved_ips


def is_safe_url(url: str, policy: Optional[SSRFPolicy] = None) -> bool:
    """Boolean helper returning True if a URL passes SSRF validation, False otherwise."""
    try:
        validate_url_for_ssrf(url, policy=policy)
        return True
    except SSRFValidationError:
        return False

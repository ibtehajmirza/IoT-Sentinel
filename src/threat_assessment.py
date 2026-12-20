from __future__ import annotations

from config import settings

SEVERITY_ORDER = ["Critical", "High", "Medium", "Low"]
SEVERITY_COLORS = {"Critical": "#ef4444", "High": "#f97316", "Medium": "#f59e0b", "Low": "#22c55e"}

ATTACK_INFO: dict[str, dict] = {
    "Benign": {
        "summary": "Normal IoT device traffic (e.g. sensor, camera or smart-plug communication).",
        "behavior": "Regular, bounded flows with protocol mixes typical of the device.",
        "implications": "No malicious activity was detected by the selected model. The model can still be wrong.",
        "defenses": ["Keep monitoring and logging.", "Keep device firmware updated."],
    },
    "DDoS": {
        "summary": "Distributed Denial of Service: many sources flood a target to exhaust bandwidth or resources.",
        "behavior": "Very high packet/flow rates, floods of ICMP, UDP, TCP SYN, HTTP or similar packets from many sources.",
        "implications": "Service outage, device unresponsiveness, collateral load on the network.",
        "defenses": ["Rate-limit and filter at the gateway.", "Review firewall rules for the targeted service.",
                     "Investigate potentially compromised IoT devices acting as sources.",
                     "Coordinate with the ISP for upstream filtering."],
    },
    "DoS": {
        "summary": "Denial of Service from a single source flooding or abusing a service.",
        "behavior": "High-rate single-source flows (SYN/UDP/TCP/HTTP floods) with abnormal flag or size patterns.",
        "implications": "Target device or gateway becomes unavailable.",
        "defenses": ["Identify and isolate the offending source device.", "Apply per-source rate limiting.",
                     "Review firewall and connection-limit settings."],
    },
    "Mirai": {
        "summary": "Traffic associated with the Mirai IoT botnet family (e.g. GRE, UDP-plain and flood variants).",
        "behavior": "Infected devices generating flood traffic on command, often with spoofed or fixed payload patterns.",
        "implications": "Compromised devices can be used for large attacks and are a persistent infection risk.",
        "defenses": ["Investigate potentially compromised IoT devices and isolate them.",
                     "Apply network segmentation for IoT devices.", "Change default credentials; update firmware."],
    },
    "Brute Force": {
        "summary": "Repeated credential-guessing attempts against a service (e.g. dictionary attacks).",
        "behavior": "Many short, similar connections to an authentication service.",
        "implications": "Account or device takeover if weak credentials are used.",
        "defenses": ["Review authentication logs for the targeted service.", "Enforce strong, unique credentials and lockouts.",
                     "Disable unused remote-access services (e.g. Telnet)."],
    },
    "Web-based": {
        "summary": "Attacks on web interfaces of devices (e.g. SQL injection, XSS, command injection, uploads).",
        "behavior": "HTTP/HTTPS requests with abnormal patterns directed at device web panels.",
        "implications": "Data exposure, remote command execution, device compromise.",
        "defenses": ["Review suspicious network connections to device web interfaces.",
                     "Restrict management interfaces to trusted networks.", "Patch firmware; deploy a web application firewall where possible."],
    },
    "Spoofing": {
        "summary": "Identity forgery such as ARP or DNS spoofing and man-in-the-middle positioning.",
        "behavior": "Unusual ARP/DNS traffic claiming addresses it does not own.",
        "implications": "Traffic interception or redirection, credential theft.",
        "defenses": ["Examine unusual traffic patterns on the local segment.", "Enable dynamic ARP inspection / static ARP entries where feasible.",
                     "Apply network segmentation and use encrypted protocols."],
    },
    "Reconnaissance": {
        "summary": "Scanning to discover hosts, open ports, operating systems or vulnerabilities.",
        "behavior": "Probing many ports/hosts with small, short flows.",
        "implications": "Usually the first step before a targeted attack; reveals the attack surface.",
        "defenses": ["Investigate the source device or host performing the scan.", "Close unused ports and services.",
                     "Review firewall rules and alert on repeated scans."],
    },
    "Other Attack": {
        "summary": "A malicious label that does not fall into the standard families used by this app.",
        "behavior": "See the specific class name for details.",
        "implications": "Treated as clearly malicious until analysed.",
        "defenses": ["Investigate the source device.", "Review suspicious network connections."],
    },
}


def severity_for(category: str, is_malicious: bool, confidence: float | None = None) -> tuple[str, str]:
    """Return (severity, reasoning)."""
    if not is_malicious:
        return "Low", "Benign traffic: no malicious activity detected by the selected model."
    base = settings.CATEGORY_SEVERITY.get(category, settings.CATEGORY_SEVERITY.get("Other Attack", "High"))
    if confidence is not None and confidence < settings.LOW_CONFIDENCE_THRESHOLD:
        capped = base if SEVERITY_ORDER.index(base) >= SEVERITY_ORDER.index("Medium") else "Medium"
        return capped, (f"{category} normally rates {base}, but model confidence "
                        f"({confidence:.0%}) is below {settings.LOW_CONFIDENCE_THRESHOLD:.0%}; "
                        "severity capped at Medium - manual review advised.")
    return base, f"{category} is rated {base} by the configured category rules."


def recommended_action(category: str, is_malicious: bool) -> str:
    if not is_malicious:
        return "No action required. No malicious activity was detected by the selected model."
    info = ATTACK_INFO.get(category, ATTACK_INFO["Other Attack"])
    return " ".join(info["defenses"][:2])


def recommendations_for(categories) -> list[tuple[str, list[str]]]:
    """Defensive recommendations for the attack categories actually detected."""
    out = []
    for c in categories:
        if c == "Benign":
            continue
        out.append((c, ATTACK_INFO.get(c, ATTACK_INFO["Other Attack"])["defenses"]))
    return out

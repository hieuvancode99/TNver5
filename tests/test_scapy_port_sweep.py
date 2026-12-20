"""nmap -sS touches each port once: detection must rely on distinct-port sweep."""
from edge_client.scapy_sniffer import OptionalScapySniffer

SYN, RST, ACK = 0x02, 0x04, 0x10


def _sniffer(port, sink):
    return OptionalScapySniffer("client1", "172.16.1.1", port, flow_callback=sink.append)


def test_single_pass_nmap_ss_scan_detected_once():
    flows = []
    sn = _sniffer(9001, flows)
    t = 1000.0
    results = [sn.process_tcp_packet_meta("172.16.1.128", SYN, p, now=t + i * 0.01)
               for i, p in enumerate([22, 80, 443, 9001, 9002, 9003])]
    sn.process_tcp_packet_meta("172.16.1.128", RST, 9001, now=t + 0.1)
    assert results[-1] == "Reconnaissance"
    assert len(flows) == 1


def test_scan_not_touching_gateway_port_ignored():
    flows = []
    sn = _sniffer(9001, flows)
    for i, p in enumerate([22, 80, 443, 8080, 9002, 9003]):
        sn.process_tcp_packet_meta("172.16.1.128", SYN, p, now=1000.0 + i * 0.01)
    assert flows == []


def test_normal_http_client_not_flagged():
    flows = []
    sn = _sniffer(9001, flows)
    for i in range(5):
        sn.process_tcp_packet_meta("172.16.1.128", SYN, 9001, now=1000.0 + i)
        sn.process_tcp_packet_meta("172.16.1.128", ACK, 9001, now=1000.0 + i + 0.001)
    assert flows == []

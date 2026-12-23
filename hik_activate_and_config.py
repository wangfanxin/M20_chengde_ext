#!/usr/bin/env python3
"""Activate an unactivated Hikvision/HIKMICRO IP camera via ISAPI RSA-AES challenge
and configure a static IPv4 address.
"""
import argparse
import base64
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request


def activate_camera(ip: str, password: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        priv = os.path.join(td, "priv.pem")
        subprocess.run(["openssl", "genrsa", "-out", priv, "1024"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        mod_out = subprocess.check_output(
            ["openssl", "rsa", "-in", priv, "-noout", "-modulus"]
        ).decode().strip()
        mod_hex = mod_out.split("=")[1].lower().zfill(256)
        pub_b64 = base64.b64encode(mod_hex.encode("ascii")).decode("ascii")

        xml = (
            f'<PublicKey version="2.0" xmlns="http://www.isapi.org/ver20/XMLSchema">'
            f"<key>{pub_b64}</key></PublicKey>"
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://{ip}/ISAPI/Security/challenge",
            data=xml,
            method="POST",
            headers={"Content-Type": "application/xml"},
        )
        chal_resp = urllib.request.urlopen(req, timeout=5).read().decode("utf-8", "ignore")
        m = re.search(r"<key>(.*?)</key>", chal_resp, re.S)
        if not m:
            raise RuntimeError(f"Unexpected challenge response: {chal_resp}")
        hex_str = base64.b64decode(m.group(1).strip()).decode("ascii").strip()

        enc_f = os.path.join(td, "enc.bin")
        dec_f = os.path.join(td, "dec.bin")
        with open(enc_f, "wb") as f:
            f.write(bytes.fromhex(hex_str))
        subprocess.run(
            ["openssl", "pkeyutl", "-decrypt", "-inkey", priv, "-in", enc_f, "-out", dec_f],
            check=True,
        )
        chal = open(dec_f, "rb").read()
        k_bytes = bytes.fromhex(chal.decode("ascii"))

        pt = chal[:16] + password.encode("utf-8")
        data = pt + b"\x00" * ((16 - len(pt) % 16) % 16)
        p_in = os.path.join(td, "in.bin")
        p_out = os.path.join(td, "out.bin")
        with open(p_in, "wb") as f:
            f.write(data)
        subprocess.run(
            ["openssl", "enc", "-aes-128-ecb", "-K", k_bytes.hex(), "-nopad", "-in", p_in, "-out", p_out],
            check=True,
        )
        ct_b64 = base64.b64encode(open(p_out, "rb").read().hex().encode("ascii")).decode("ascii")

        xml_act = (
            f'<ActivateInfo version="2.0" xmlns="http://www.isapi.org/ver20/XMLSchema">'
            f"<password>{ct_b64}</password></ActivateInfo>"
        ).encode("utf-8")
        req2 = urllib.request.Request(
            f"http://{ip}/ISAPI/System/activate",
            data=xml_act,
            method="PUT",
            headers={"Content-Type": "application/xml"},
        )
        with urllib.request.urlopen(req2, timeout=5) as r2:
            print("Activate OK:", r2.status, r2.read().decode("utf-8", "ignore").strip())


def set_static_ip(ip: str, user: str, password: str, new_ip: str, mask: str, gw: str) -> None:
    mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    mgr.add_password(None, f"http://{ip}/", user, password)
    op = urllib.request.build_opener(urllib.request.HTTPDigestAuthHandler(mgr))
    net_xml = op.open(f"http://{ip}/ISAPI/System/Network/interfaces/1", timeout=5).read().decode("utf-8", "ignore")
    net_xml = re.sub(r"<addressingType>.*?</addressingType>", "<addressingType>static</addressingType>", net_xml, count=1)
    net_xml = re.sub(r"(<IPAddress>.*?<ipAddress>).*?(</ipAddress>)", rf"\g<1>{new_ip}\g<2>", net_xml, count=1, flags=re.S)
    net_xml = re.sub(r"<subnetMask>.*?</subnetMask>", f"<subnetMask>{mask}</subnetMask>", net_xml, count=1)
    net_xml = re.sub(r"(<DefaultGateway>.*?<ipAddress>).*?(</ipAddress>)", rf"\g<1>{gw}\g<2>", net_xml, count=1, flags=re.S)

    req = urllib.request.Request(
        f"http://{ip}/ISAPI/System/Network/interfaces/1",
        data=net_xml.encode("utf-8"),
        method="PUT",
        headers={"Content-Type": "application/xml"},
    )
    try:
        with op.open(req, timeout=5) as r:
            body = r.read().decode("utf-8", "ignore").strip()
            print("Set static IP resp:", r.status, body)
            if "rebootRequired" in body:
                print("Triggering camera reboot to apply new IP...")
                req_rb = urllib.request.Request(f"http://{ip}/ISAPI/System/reboot", data=b"", method="PUT")
                try:
                    with op.open(req_rb, timeout=5) as rr:
                        print("Reboot resp:", rr.status, rr.read().decode("utf-8", "ignore").strip())
                except Exception as er:
                    print("Reboot note:", er)
    except Exception as e:
        print("Set static IP note (expected if camera switched IP immediately):", e)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ip", required=True)
    p.add_argument("--user", default="admin")
    p.add_argument("--password", required=True)
    p.add_argument("--activate", action="store_true")
    p.add_argument("--new-ip")
    p.add_argument("--mask", default="255.255.255.0")
    p.add_argument("--gateway", default="10.21.31.1")
    args = p.parse_args()
    if args.activate:
        activate_camera(args.ip, args.password)
    if args.new_ip:
        set_static_ip(args.ip, args.user, args.password, args.new_ip, args.mask, args.gateway)

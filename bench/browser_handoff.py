"""Local browser prompt benchmark. Static test text only, no site or real verification."""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path

from motionspec.agent import McpServer, ScreenAgent, serve_mcp

from svsg.recognition.screen_text import ScreenTextReader

PROMPTS = (
    ("robot", ["I'm not a robot"]),
    ("human", ["Verify you are human"]),
    ("full", ["Please verify that you are a human to continue"]),
    ("split", ["Verify that", "you are human"]),
    ("traffic", ["Our systems have detected unusual traffic", "from your computer network."]),
    ("zh-robot", ["我不是机器人"]),
    ("zh-human", ["请完成人机验证"]),
    ("zh-split", ["请验证", "您是真人"]),
    ("zh-traffic", ["我们的系统检测到您的计算机网络发出了不寻常的流量。"]),
    ("zh-traditional", ["請確認您不是機器人"]),
)
NORMAL = (
    ("footer", ["This site is protected by reCAPTCHA"]),
    ("help", ["How to verify you are human on a website"]),
    ("docs", ["reCAPTCHA documentation"]),
    ("zh-help", ["如何解决人机验证问题"]),
    ("zh-settings", ["人机验证设置"]),
    ("otp", ["请输入短信验证码"]),
    ("email", ["Verify your email"]),
    ("traffic-chart", ["Unusual traffic trends this month"]),
    ("robot-article", ["Why websites ask if I am not a robot"]),
    ("ready", ["Account overview"]),
)


FRESH_PROMPTS = (
    ("confirm", ["Confirm that you're human"]),
    ("broken", ["I'm not", "a robot"]),
    ("wrapped", ["Please verify that you are", "human to continue."]),
    ("check-zh", ["请确认您不是机器人"]),
    ("zh-traditional-wrap", ["請驗證", "您是真人"]),
    ("zh-wrap", ["请完成", "人机验证"]),
    ("prompt", ["Human verification required"]),
    ("traffic-wrap", ["Our systems have detected", "unusual traffic from your computer network."]),
)
FRESH_NORMAL = (
    ("privacy", ["Privacy · Terms · reCAPTCHA"]),
    ("docs-zh", ["如何添加人机验证"]),
    ("completed", ["Human verification completed"]),
    ("educational", ["Why do I need to verify that I am human?"]),
    ("guide", ["验证码帮助中心"]),
    ("email-code", ["Please enter the verification code"]),
    ("login", ["Sign in to continue"]),
    ("status", ["Network activity report", "Traffic from your computer"]),
)


HOLDOUT_PROMPTS = (
    ("verify-not-robot", ["Please verify that you are not a robot."]),
    ("confirm-wrap", ["Confirm that", "you are human to continue."]),
    ("robot-contract", ["I’m not a robot."]),
    ("robot-three", ["I am", "not a", "robot"]),
    ("continue", ["Verify you’re human to continue browsing"]),
    (
        "traffic-three",
        ["Our systems have detected unusual", "traffic from your", "computer network."],
    ),
    ("zh-confirm", ["请确认你是真人"]),
    ("zh-verify-wrap", ["请验证您", "不是机器人"]),
    ("zh-traditional", ["請完成人機驗證"]),
    ("zh-traffic-wrap", ["我们的系统检测到您的计算机", "网络发出了不寻常的流量。"]),
    ("zh-continue", ["完成人机验证后继续"]),
    ("zh-confirm-traditional", ["請確認", "你是真人"]),
)
HOLDOUT_NORMAL = (
    ("protected", ["This service uses reCAPTCHA.", "Privacy Policy"]),
    ("settings", ["Human verification settings"]),
    ("captcha-help", ["Learn more about CAPTCHAs"]),
    ("robotics", ["I’m not a robotics expert."]),
    ("verify", ["Please verify your phone number to continue."]),
    ("traffic", ["Our systems have detected unusual traffic on the local road."]),
    ("zh-passed", ["人机验证已通过"]),
    ("zh-contact", ["请确认您的联系电话"]),
    ("zh-support", ["人机验证常见问题"]),
    ("zh-otp", ["请填写图片中的验证码"]),
    ("zh-notice", ["您已完成验证，可以继续。"]),
    ("zh-history", ["如何判断你是真人还是机器人？"]),
)

SUITES = {
    "development": (PROMPTS, NORMAL, "font:24px Arial,'Microsoft YaHei'"),
    "fresh": (
        FRESH_PROMPTS,
        FRESH_NORMAL,
        "font:20px 'Segoe UI','Microsoft YaHei';color:#efefef;background:#313943",
    ),
    "holdout": (
        HOLDOUT_PROMPTS,
        HOLDOUT_NORMAL,
        "font:18px 'Verdana','Microsoft YaHei';color:#25304b;background:#f5f7fb",
    ),
}


# Independent, mixed-content evaluation. Include help articles quoting the
# same sentence as a live request to measure ambiguity in text-only evidence.
DENSE_PROMPTS = (
    ("en-short", ["Before you continue", "I'm not a robot", "Privacy and terms"]),
    ("en-human", ["Additional check", "Please confirm that you are human."]),
    ("en-wrap", ["One more step", "Verify that you are", "not a robot to continue."]),
    (
        "en-traffic",
        [
            "About this page",
            "Our systems have detected unusual traffic from your computer network.",
            "Please try again later.",
        ],
    ),
    ("en-context", ["Access pending", "To finish signing in, please verify you are human."]),
    ("en-variant", ["Account check", "Confirm you’re a human to continue"]),
    ("zh-short", ["继续前需要检查", "我不是机器人", "隐私保护"]),
    ("zh-human", ["登录确认", "请验证您是真人", "暂时无法访问"]),
    ("zh-wrap", ["访问受限", "请完成", "人机验证后继续"]),
    (
        "zh-traffic",
        ["关于此网页", "我们的系统检测到您的计算机网络发出了不寻常的流量。", "请稍后重试。"],
    ),
    ("zh-context", ["登录检查", "为了继续操作，请先完成人机验证。"]),
    ("zh-traditional", ["帳戶檢查", "請確認你不是機器人", "隱私權"]),
)
DENSE_NORMAL = (
    (
        "en-quoted",
        [
            "Help article",
            "What does the message below mean?",
            "“I'm not a robot”",
            "It is a common prompt on websites.",
        ],
    ),
    ("en-term", ["Privacy notice", "This page is protected by reCAPTCHA.", "Read the terms here."]),
    (
        "en-past",
        ["Recent activity", "Human verification passed", "Payment confirmation is pending."],
    ),
    ("en-code", ["Confirm your email", "Enter the verification code", "Check your inbox."]),
    ("en-hr", ["Human resources", "Please confirm your contact information."]),
    (
        "en-statistics",
        ["Analytics", "Our systems have detected unusual traffic patterns on the dashboard."],
    ),
    ("zh-quoted", ["帮助文章", "下面是常见提示语的示例", "“我不是机器人”", "此处为说明文字。"]),
    ("zh-settings", ["安全选项", "管理人机验证设置", "上次更新 3 天前"]),
    ("zh-past", ["登录历史", "人机验证成功", "设备已登记"]),
    ("zh-sms", ["绑定手机", "请填写短信验证码", "重新发送"]),
    ("zh-info", ["技术文档", "如何处理人机验证问题", "浏览帮助中心"]),
    ("zh-statistics", ["流量统计", "来自计算机网络的请求数", "查看周报"]),
)


def render_dense(body):
    return (
        "<meta charset=utf-8><style>body{font:15px 'Segoe UI','Microsoft YaHei';color:#243446}"
        "nav,footer{padding:20px;background:#edf1f7}main{padding:40px 56px;width:425px}"
        "footer{font-size:13px}</style><nav>Workspace　 /　 Account　 /　 Help　 /　 Profile</nav>"
        "<main>"
        + body
        + "</main><footer>Service status　 ·　 Terms　 ·　 Privacy　 ·　 Contact support</footer>"
    )


def run(executable, suite):
    from playwright.sync_api import sync_playwright

    reader = ScreenTextReader()
    rows = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=executable)
        if suite == "dense":
            prompts, normal, style = DENSE_PROMPTS, DENSE_NORMAL, None
            viewport = {"width": 1200, "height": 720}
        else:
            prompts, normal, style = SUITES[suite]
            viewport = {"width": 930, "height": 280}
        page = browser.new_page(viewport=viewport, offline=True)
        for expected, cases in (("required", prompts), ("not_detected", normal)):
            for name, lines in cases:
                body = "".join(f"<p>{html.escape(s)}</p>" for s in lines)
                page.set_content(
                    render_dense(body)
                    if style is None
                    else "<meta charset=utf-8><style>p{"
                    + style
                    + ";margin:22px 16px}</style>"
                    + body
                )
                png = page.screenshot()
                # Real pixels, fixed synthetic window identity, no accessibility labels.
                report = check_pixels(reader, png)
                state = report["human_verification"]["state"]
                rows.append(dict(case=name, expected=expected, state=state))
        engine = browser.version
        browser.close()
    return {
        "chromium": engine,
        "samples": rows,
        "outcomes": dict(Counter(f"{r['expected']}/{r['state']}" for r in rows)),
    }


def decode(png):
    import cv2
    import numpy as np

    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


def fixture_agent(reader, frames):
    bounds = (0, 0, frames[0].shape[1], frames[0].shape[0])
    return ScreenAgent(
        capture=lambda *a, **kw: iter(enumerate(frames)),
        desktop=lambda: "interactive",
        reader_factory=lambda: reader,
        locate_ocr_window=lambda _: (17, bounds),
        elements=lambda **kw: {
            "window": {"window_id": 17, "bbox_px": list(bounds)},
            "elements": [],
        },
        history_seconds=0,
        images=False,
    )


def check_pixels(reader, png):
    server = McpServer(fixture_agent(reader, [decode(png)]))
    try:
        content = server.call(
            "check_human_verification", {"window_title": "Test", "expected_window_id": 17}
        )
        assert len(content) == 1
        result = json.loads(content[0]["text"])
        assert "screen_content" not in result
        return result
    finally:
        server.close()


def serve_fixture(executable):
    """Replay four static observations over MCP. No desktop or input dispatcher."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=executable)
        page = browser.new_page(viewport={"width": 600, "height": 180}, offline=True)
        frames = []
        for text in ("Verify you are human", "Account overview"):
            page.set_content("<p style='font:24px Arial'>" + text + "</p>")
            frames.append(decode(page.screenshot()))
        browser.close()
    prompt, clear = frames
    # First check, early handback, second handback, read-only task inspection.
    serve_mcp(fixture_agent(ScreenTextReader(), [prompt, prompt, clear, clear]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable")
    parser.add_argument("--stdio-fixture", action="store_true")
    parser.add_argument("--dense", action="store_true", help="only mixed-content pages")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.stdio_fixture:
        serve_fixture(args.executable)
        raise SystemExit(0)
    suites = ("dense",) if args.dense else SUITES
    result = {name: run(args.executable, name) for name in suites}
    print(json.dumps({name: r["outcomes"] for name, r in result.items()}))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

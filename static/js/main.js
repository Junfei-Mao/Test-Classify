const demoText =
    "市民反映小区地下车库长期渗水，墙体发霉且存在积水，影响正常出行，希望相关部门尽快协调处理。";

const form = document.getElementById("predictForm");
const contentInput = document.getElementById("content");
const resultBox = document.getElementById("resultBox");
const fillDemoButton = document.getElementById("fillDemo");

function renderResult(payload, tone = "neutral") {
    resultBox.className = `result-box ${tone}`;
    resultBox.innerHTML = payload;
}

function escapeHtml(value) {
    return value
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");
}

fillDemoButton.addEventListener("click", () => {
    contentInput.value = demoText;
    contentInput.focus();
});

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const content = contentInput.value.trim();
    if (!content) {
        renderResult("<p>请输入要分类的文本内容。</p>", "warning");
        return;
    }

    renderResult("<p>正在请求接口，请稍候...</p>", "loading");

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ content }),
        });

        const data = await response.json();
        if (!response.ok || !data.success) {
            const message = escapeHtml(data.error || "请求失败");
            renderResult(`<p><strong>请求失败：</strong>${message}</p>`, "warning");
            return;
        }

        renderResult(
            `
                <div class="result-label">预测标签</div>
                <div class="result-value">${escapeHtml(data.label)}</div>
                <div class="result-meta">输入长度：${data.content_length} 字符</div>
            `,
            "success",
        );
    } catch (error) {
        const fallback = window.APP_STATE?.modelError || "接口请求异常，请检查 Flask 服务是否正常启动。";
        renderResult(`<p><strong>请求失败：</strong>${escapeHtml(fallback)}</p>`, "warning");
    }
});

if (window.APP_STATE && !window.APP_STATE.modelReady && window.APP_STATE.modelError) {
    renderResult(
        `<p><strong>提示：</strong>${escapeHtml(window.APP_STATE.modelError)}</p>`,
        "warning",
    );
}

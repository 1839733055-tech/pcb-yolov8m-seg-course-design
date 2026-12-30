#!/usr/bin/env bash
# 一键创建公开 GitHub 仓库并推送本目录代码。
# 在 Git Bash 中运行：
#   export GITHUB_TOKEN="你的PersonalAccessToken"
#   bash push_to_github.sh [仓库名]
# 注意：token 只从环境变量读取，不写入任何文件或 git 配置。

set -euo pipefail
: "${GITHUB_TOKEN:?请先设置环境变量 GITHUB_TOKEN（需 repo 权限的 Personal Access Token）}"

REPO_NAME="${1:-pcb-yolov8m-seg-course-design}"
API="https://api.github.com"
AUTH="Authorization: Bearer ${GITHUB_TOKEN}"

USER=$(curl -fsSL -H "$AUTH" -H "Accept: application/vnd.github+json" "${API}/user" \
  | sed -n 's/.*"login": "\([^"]*\)".*/\1/p' | head -n 1)
if [ -z "$USER" ]; then
  echo "无法获取 GitHub 用户名，请检查 token 是否有效" >&2
  exit 1
fi

if curl -fsSL -o /dev/null -H "$AUTH" "${API}/repos/${USER}/${REPO_NAME}"; then
  echo "仓库已存在：${USER}/${REPO_NAME}"
else
  curl -fsSL -X POST -H "$AUTH" -H "Accept: application/vnd.github+json" \
    -d "{\"name\":\"${REPO_NAME}\",\"description\":\"YOLOv8m-seg PCB defect detection course design reproduction\",\"public\":true}" \
    "${API}/user/repos" > /dev/null
  echo "已创建公开仓库：${USER}/${REPO_NAME}"
fi

git init -q
git add -A
git -c user.name="CourseDesign" -c user.email="coursedesign@local" \
  commit -q -m "Add YOLOv8m-seg PCB defect detection reproduction code and results" || true
git remote remove origin 2>/dev/null || true
git -c http.extraheader="AUTHORIZATION: bearer ${GITHUB_TOKEN}" \
  push -q -u "https://github.com/${USER}/${REPO_NAME}.git" HEAD:main

echo "推送完成：https://github.com/${USER}/${REPO_NAME}"

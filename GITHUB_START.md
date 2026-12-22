# Publish to your GitHub

Repository suggestion: `support-intelligence-portfolio`.

Choose whether it is public (recruiters can view without login) or private (you control access). Review the files and confirm that you are comfortable publishing them. This archive contains synthetic data only. A license is intentionally not chosen on your behalf.

## GitHub CLI on your Mac

After extracting this ZIP, open Terminal in the extracted project directory:

```bash
gh auth login
git init
git add .
git commit -m "Add AI support intelligence portfolio"
gh repo create support-intelligence-portfolio --public --source=. --remote=origin --push
```

Use `--private` instead of `--public` if desired. This creates a NEW repository; if that name exists, choose another or use a known existing repository carefully. Install the official GitHub CLI if it is not available. Do not share passwords or personal access tokens in chat. Follow GitHub's browser authentication flow.

## Browser alternative

- Create a new repository on GitHub using your signed-in account.
- Extract the archive locally; upload the source files and folders, preserving their structure and including hidden files such as `.github/workflows/ci.yml`.
- Commit the initial project and verify that README.md renders and the Actions workflow runs.

Uploading the ZIP itself is not the same as publishing browsable source code: extract it first. After publishing, copy the repository URL into your resume as a project link.

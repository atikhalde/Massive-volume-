FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[yahoo]"
COPY config ./config
ENV PYTHONUNBUFFERED=1
ENV TZ=Asia/Kolkata
CMD ["volscan", "live-yahoo", "--feed", "yfinance", "--tickers", "ALL", "--telegram", "--wait-for-open"]

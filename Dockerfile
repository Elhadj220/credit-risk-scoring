FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
ENV DEBUG=False DATABASE_URL=sqlite:////data/db.sqlite3

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY . .
RUN DEBUG=True python manage.py collectstatic --noinput \
    && useradd --system app && mkdir -p /data && chown app /data
USER app

EXPOSE 8000
CMD ["sh", "-c", "python manage.py migrate --noinput && python create_admin.py && gunicorn api.wsgi:application --bind 0.0.0.0:${PORT:-8000}"]

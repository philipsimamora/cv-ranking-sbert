#!/bin/sh
set -e

SSL_DIR="/var/lib/postgresql/ssl"
mkdir -p "$SSL_DIR"

if [ ! -f "$SSL_DIR/server.key" ] || [ ! -f "$SSL_DIR/server.crt" ]; then
    openssl req -new -x509 -days 365 -nodes \
        -subj "/CN=cv-postgres" \
        -out "$SSL_DIR/server.crt" \
        -keyout "$SSL_DIR/server.key"
fi

chown postgres:postgres "$SSL_DIR/server.key" "$SSL_DIR/server.crt"
chmod 600 "$SSL_DIR/server.key"
chmod 644 "$SSL_DIR/server.crt"

exec docker-entrypoint.sh postgres \
    -c ssl=on \
    -c ssl_cert_file="$SSL_DIR/server.crt" \
    -c ssl_key_file="$SSL_DIR/server.key"

#!/usr/bin/env bash
# Installe et active le plugin assistantia dans un conteneur GLPI (après l'assistant d'installation web).
#   bash deploiement/installer_plugin.sh            # conteneur « glpi » du docker-compose
#   CONTENEUR=mon-glpi bash deploiement/installer_plugin.sh
set -euo pipefail
cd "$(dirname "$0")/.."
C=${CONTENEUR:-$(docker compose ps -q glpi 2>/dev/null || true)}
C=${C:-glpi}
GLPI=/var/www/html/glpi
if ! docker exec "$C" test -f "$GLPI/plugins/assistantia/setup.php"; then
    docker cp glpi_plugin/assistantia "$C:$GLPI/plugins/"
    docker exec "$C" chown -R www-data:www-data "$GLPI/plugins/assistantia"
fi
docker exec -u www-data "$C" php "$GLPI/bin/console" plugin:install -u glpi --force assistantia
docker exec -u www-data "$C" php "$GLPI/bin/console" plugin:enable assistantia
docker exec -u www-data "$C" php "$GLPI/bin/console" cache:clear
echo "Plugin assistantia installé et activé dans $C."

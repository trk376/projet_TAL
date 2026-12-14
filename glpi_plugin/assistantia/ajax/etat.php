<?php

/**
 * État de l'assistant pour un ticket, interrogé toutes les secondes par public/js/attente.js.
 * Script « legacy » : le pare-feu GLPI impose une session connectée ; on vérifie en plus que
 * l'utilisateur peut lire le ticket. Ne renvoie aucun contenu de suivi.
 */

// Doit rester contenu dans GLPI_TEXTE_ATTENTE (pipeline_glpi.py).
const ASSISTANTIA_MARQUEUR = 'analyse votre demande';

header('Content-Type: application/json; charset=UTF-8');
Html::header_nocache();

/** @var \DBmysql $DB */
global $DB;

$id = (int) ($_GET['tickets_id'] ?? 0);
$ticket = new Ticket();
if ($id <= 0 || !$ticket->can($id, READ)) {
    http_response_code(403);
    echo json_encode(['erreur' => 'accès refusé']);
    return;
}

$table = ITILFollowup::getTable();
$maintenant = strtotime($_SESSION['glpi_currenttime'] ?? date('Y-m-d H:i:s'));

$attente = $DB->request([
    'SELECT' => ['id', 'date_creation'],
    'FROM'   => $table,
    'WHERE'  => [
        'itemtype'   => 'Ticket',
        'items_id'   => $id,
        'is_private' => 0,
        'content'    => ['LIKE', '%' . ASSISTANTIA_MARQUEUR . '%'],
    ],
    'ORDER'  => 'id DESC',
    'LIMIT'  => 1,
])->current();

$publics = $DB->request([
    'SELECT' => ['id'],
    'FROM'   => $table,
    'WHERE'  => ['itemtype' => 'Ticket', 'items_id' => $id, 'is_private' => 0],
]);
$dernier = 0;
$nombre = 0;
foreach ($publics as $ligne) {
    $nombre++;
    $dernier = max($dernier, (int) $ligne['id']);
}

echo json_encode([
    'en_cours'      => (bool) $attente,
    'ecoule_s'      => $attente ? max(0, $maintenant - strtotime($attente['date_creation'])) : null,
    'dernier_suivi' => $dernier,
    'nb_suivis'     => $nombre,
    'statut'        => (int) $ticket->fields['status'],
    'age_ticket_s'  => max(0, $maintenant - strtotime($ticket->fields['date_creation'] ?? $ticket->fields['date'])),
]);

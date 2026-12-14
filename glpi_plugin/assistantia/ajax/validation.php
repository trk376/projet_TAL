<?php

/**
 * Validation des réponses de l'assistant depuis GLPI (public/js/validation.js).
 *
 *   GET  ?tickets_id=N   état de la validation dans ce ticket
 *   GET  ?liste=1        tickets qui attendent une décision (badge)
 *   POST {tickets_id, decision: "ajouter"|"refuser"}   enregistre la décision
 *
 * Le pipeline publie une note privée « … [validation #ID] ». La décision est enregistrée ici
 * comme note privée « … [decision #ID ajouter|refuser] », signée par le technicien, sans mail ;
 * pipeline_glpi.py la lit, ajoute (ou non) la réponse à la mémoire, puis publie
 * « … [memoire #ID ajoutee|refusee] ». Ce script n'écrit jamais dans la mémoire lui-même.
 *
 * Réservé à l'interface technicien (« central ») avec le droit de voir les suivis privés.
 * Protection CSRF : celle du noyau GLPI (en-têtes Sec-Fetch-Site / Origin).
 */

header('Content-Type: application/json; charset=UTF-8');
Html::header_nocache();

/** @var \DBmysql $DB */
global $DB;

function assistantia_repondre(int $code, array $donnees): void
{
    http_response_code($code);
    echo json_encode($donnees);
}

function assistantia_texte(array $suivi): string
{
    return html_entity_decode(strip_tags((string) $suivi['content']), ENT_QUOTES | ENT_HTML5, 'UTF-8');
}

/** Notes privées de l'assistant et décisions d'un ticket, de la plus ancienne à la plus récente. */
function assistantia_notes(int $ticket_id): array
{
    global $DB;
    $notes = [];
    $requete = $DB->request([
        'SELECT' => ['id', 'users_id', 'content', 'date_creation'],
        'FROM'   => ITILFollowup::getTable(),
        'WHERE'  => [
            'itemtype'   => 'Ticket',
            'items_id'   => $ticket_id,
            'is_private' => 1,
            'OR'         => [
                ['content' => ['LIKE', '%[validation #%']],
                ['content' => ['LIKE', '%[decision #%']],
                ['content' => ['LIKE', '%[memoire #%']],
            ],
        ],
        'ORDER'  => 'id ASC',
    ]);
    foreach ($requete as $ligne) {
        $notes[] = $ligne;
    }
    return $notes;
}

/** État de la dernière réponse à valider du ticket. */
function assistantia_etat(int $ticket_id): array
{
    $etat = ['etat' => 'aucune'];
    $id_reponse = null;
    foreach (assistantia_notes($ticket_id) as $note) {
        $texte = assistantia_texte($note);
        if (preg_match('/\[validation #(\d+)\]/', $texte, $m)) {
            $id_reponse = (int) $m[1];
            $etat = ['etat' => 'a_valider', 'reponse' => $id_reponse, 'depuis' => $note['date_creation']];
        } elseif ($id_reponse !== null && preg_match('/\[decision #(\d+) (ajouter|refuser)\]/', $texte, $m)
                  && (int) $m[1] === $id_reponse && $etat['etat'] !== 'appliquee') {
            $etat = [
                'etat'     => 'decidee',
                'reponse'  => $id_reponse,
                'decision' => $m[2],
                'par'      => getUserName((int) $note['users_id']),
                'le'       => $note['date_creation'],
            ];
        } elseif ($id_reponse !== null && preg_match('/\[memoire #(\d+) (ajoutee|refusee)\]/', $texte, $m)
                  && (int) $m[1] === $id_reponse) {
            $etat = ['etat' => 'appliquee', 'reponse' => $id_reponse, 'resultat' => $m[2]]
                + (isset($etat['par']) ? ['par' => $etat['par']] : []);
        }
    }
    return $etat;
}

function assistantia_est_technicien(): bool
{
    return Session::getCurrentInterface() === 'central'
        && Session::haveRight(ITILFollowup::$rightname, ITILFollowup::SEEPRIVATE);
}

if (!assistantia_est_technicien()) {
    assistantia_repondre(403, ['erreur' => 'réservé aux techniciens']);
    return;
}

$methode = $_SERVER['REQUEST_METHOD'] ?? 'GET';

if ($methode === 'GET' && !empty($_GET['liste'])) {
    // Badge : tickets ouverts (non résolus, hors corbeille) dont la dernière réponse attend une décision.
    $marqueurs = $DB->request([
        'SELECT'     => ['f.items_id'],
        'DISTINCT'   => true,
        'FROM'       => ITILFollowup::getTable() . ' AS f',
        'INNER JOIN' => [
            Ticket::getTable() . ' AS t' => ['ON' => ['f' => 'items_id', 't' => 'id']],
        ],
        'WHERE'      => [
            'f.itemtype'   => 'Ticket',
            'f.is_private' => 1,
            'f.content'    => ['LIKE', '%[validation #%'],
            't.is_deleted' => 0,
            't.status'     => ['<', CommonITILObject::SOLVED],
        ],
        'ORDER'      => 'f.items_id DESC',
        'LIMIT'      => 200,
    ]);
    $tickets = [];
    foreach ($marqueurs as $ligne) {
        $id = (int) $ligne['items_id'];
        $ticket = new Ticket();
        if (!$ticket->can($id, READ)) {
            continue;
        }
        if (assistantia_etat($id)['etat'] === 'a_valider') {
            $tickets[] = ['id' => $id, 'titre' => (string) $ticket->fields['name']];
        }
    }
    assistantia_repondre(200, ['nombre' => count($tickets), 'tickets' => array_slice($tickets, 0, 20)]);
    return;
}

$entree = $methode === 'POST' ? (json_decode((string) file_get_contents('php://input'), true) ?: []) : $_GET;
$ticket_id = (int) ($entree['tickets_id'] ?? 0);
$ticket = new Ticket();
if ($ticket_id <= 0 || !$ticket->can($ticket_id, READ)) {
    assistantia_repondre(403, ['erreur' => 'accès refusé']);
    return;
}

if ($methode === 'GET') {
    assistantia_repondre(200, assistantia_etat($ticket_id));
    return;
}

if ($methode !== 'POST') {
    assistantia_repondre(405, ['erreur' => 'méthode non permise']);
    return;
}

$decision = (string) ($entree['decision'] ?? '');
if (!in_array($decision, ['ajouter', 'refuser'], true)) {
    assistantia_repondre(400, ['erreur' => 'décision inconnue']);
    return;
}
$etat = assistantia_etat($ticket_id);
if ($etat['etat'] !== 'a_valider') {
    assistantia_repondre(409, ['erreur' => 'aucune réponse en attente de décision'] + $etat);
    return;
}
$suivi = new ITILFollowup();
$entree_suivi = ['itemtype' => 'Ticket', 'items_id' => $ticket_id];
if (!$suivi->can(-1, CREATE, $entree_suivi)) {
    assistantia_repondre(403, ['erreur' => 'droit d\'ajouter un suivi manquant']);
    return;
}
$libelle = $decision === 'ajouter'
    ? 'ajouter la réponse à la mémoire de l\'assistant'
    : 'ne pas ajouter la réponse à la mémoire de l\'assistant';
$ok = $suivi->add($entree_suivi + [
    'content'        => '[Assistant IA] Décision du technicien : ' . $libelle
        . ' [decision #' . $etat['reponse'] . ' ' . $decision . ']',
    'is_private'     => 1,
    'users_id'       => Session::getLoginUserID(),
    '_disablenotif'  => true,
]);
if (!$ok) {
    assistantia_repondre(500, ['erreur' => 'suivi non enregistré']);
    return;
}
assistantia_repondre(200, assistantia_etat($ticket_id));

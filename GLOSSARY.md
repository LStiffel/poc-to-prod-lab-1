# Tagging de questions

POC qui prédit, pour une question posée par un utilisateur, l'ensemble des tags techniques qui la décrivent. Deux approches sont comparées : un modèle ML classique et un modèle BERT fine-tuné.

## Langage

**Question** :
Le texte court écrit par un utilisateur pour poser son problème, réduit à son titre (pas de corps, pas de code).
_Éviter_ : post, titre, requête, entrée

**Tag** :
Un libellé technique (langage, framework, concept) rattaché à une Question ; une Question en porte un ou plusieurs.
_Éviter_ : label, étiquette, catégorie, classe

**Tagging** :
L'action d'attribuer à une Question un ensemble non ordonné d'au moins un Tag, pris dans le Vocabulaire de Tags.
_Éviter_ : classification, catégorisation

**Vocabulaire de Tags** :
L'ensemble fermé des Tags que le système sait attribuer : les 50 Tags les plus fréquents du corpus. Un Tag hors de ce vocabulaire est dit *inconnu* et n'est jamais prédit.
_Éviter_ : classes, label set, top-K

**Modèle** :
L'une des deux approches apprises qui font l'objet du POC : le modèle ML classique (TF-IDF) et le modèle BERT fine-tuné.
_Éviter_ : classifieur, système, approche

**Baseline** :
Une règle simple, sans apprentissage, qui produit un Tagging uniquement pour servir de point de repère aux scores des Modèles ; ce n'est pas un Modèle.
_Éviter_ : modèle naïf, modèle de référence

**Tags de référence** :
Les Tags connus réellement associés à une Question dans le corpus, auxquels on compare le Tagging produit.
_Éviter_ : ground truth, vérité terrain, y_true

# Translation check

Rows read: 1280 ({'de': 320, 'fr': 320, 'it': 320, 'original': 320})

| Language | Translated documents | Passed every check | Dropped |
|---|---|---|---|
| de | 320 | 319 | 1 |
| fr | 320 | 310 | 10 |
| it | 320 | 305 | 15 |

## Why documents were dropped

- de: digits changed (1)
- fr: digits changed (10)
- it: English left (15)

## Every failure

- it D0134: English left in line 7: ['payable'] in 'Quanto premio è payable ogni anno?'
- fr D0177: [4] digits changed: 'Normal incidents receive a response within 1 hour.' -> "Les incidents normaux reçoivent une réponse dans un délai d'une heure."
- fr D0125: [3] digits changed: 'A cancellation notice of 1 month before the end of the term is required.' -> "Un préavis de résiliation d'un mois avant la fin de l'échéance est requis."
- it D0241: English left in line 4: ['payable'] in 'Il canone di locazione di EUR 3.400,00 è payable ogni mese.'
- de D0142: [5] digits changed: 'A cancellation notice of 1 month before the end of the term is required.' -> 'Eine Kündigung muss einen Monat vor Ablauf der Laufzeit erfolgen.'
- it D0020: English left in line 6: ['payable'] in "L'affitto di CHF 6.800,00 è payable ogni mese."
- it D0149: English left in line 9: ['payable'] in 'Quanto premio è payable ogni anno?'
- it D0143: English left in line 10: ['payable'] in 'Quanto premio è payable ogni anno?'
- it D0011: English left in line 1: ['payable'] in "L'affitto di CHF 1.650,00 è payable ogni mese."
- fr D0172: [2] digits changed: 'Critical incidents receive a response within 1 hour.' -> "Les incidents critiques reçoivent une réponse dans un délai d'une heure."
- it D0027: English left in line 3: ['payable'] in "L'affitto di CHF 7.400,00 è payable ogni mese."
- it D0135: English left in line 8: ['payable'] in 'Quanto premio è payable ogni anno?'
- fr D0142: [5] digits changed: 'A cancellation notice of 1 month before the end of the term is required.' -> "Un préavis de résiliation d'un mois avant la fin de la période est requis."
- it D0242: English left in line 3: ['payable'] in 'Il canone di locazione di CHF 3.150,00 è payable ogni mese.'
- it D0145: English left in line 11: ['payable'] in 'Quanto premio è payable ogni anno?'
- fr D0124: [3] digits changed: 'The policy may be cancelled with 1 month notice before the end of the term.' -> "La police peut être résiliée avec un préavis d'un mois avant la fin de la période."
- fr D0037: [4] digits changed: 'Once probation has ended, either party may terminate with 1 month notice.' -> "Une fois la période d'essai terminée, chaque partie peut résilier le contrat avec un préavis d'un mois."
- it D0078: English left in line 6: ['payable'] in "L'importo totale payable è di EUR 54.000,00."
- fr D0241: [6] digits changed: 'The tenant may terminate the lease with 1 month notice.' -> "Le locataire peut résilier le bail avec un préavis d'un mois."
- it D0030: English left in line 5: ['payable'] in 'Il canone di locazione di CHF 2.450,00 è payable ogni mese.'
- it D0245: English left in line 1: ['payable'] in "L'affitto di EUR 4.100,00 è payable ogni mese."
- fr D0021: [5] digits changed: 'The landlord may terminate the lease with 1 month notice.' -> "Le bailleur peut résilier le bail avec un préavis d'un mois."
- fr D0020: [3] digits changed: 'The landlord may terminate the lease with 1 month notice.' -> "Le bailleur peut résilier le contrat de bail avec un préavis d'un mois."
- it D0083: English left in line 1: ['payable'] in "L'importo totale payable è di EUR 56.000,00."
- it D0016: English left in line 7: ['payable'] in "L'affitto di CHF 9.600,00 è payable ogni mese."
- fr D0134: [6] digits changed: 'A cancellation notice of 1 month before the end of the term is required.' -> "Un préavis de résiliation d'un mois avant la fin de la période est requis."

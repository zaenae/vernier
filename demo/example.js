const EXAMPLE = {
 "text": "INVOICE INV-20418\nfrom Harbor Supply / date 3 March 2026\ncc: Greta Lind\n12 desk lamps, €18.40 each\n40 packing tape, €2.15 each  correction: make the packing tape 45, not 40\ntotal due €317.55\ncall me if anything is unclear",
 "schema": {
  "type": "object",
  "properties": {
   "seller": {
    "type": "string"
   },
   "invoice_number": {
    "type": "string"
   },
   "issued": {
    "type": "string",
    "format": "date"
   },
   "lines": {
    "type": "array",
    "items": {
     "type": "object",
     "properties": {
      "description": {
       "type": "string"
      },
      "quantity": {
       "type": "integer"
      },
      "unit_price": {
       "type": "number"
      }
     },
     "required": [
      "description",
      "quantity",
      "unit_price"
     ],
     "additionalProperties": false
    }
   },
   "total": {
    "type": "number"
   },
   "currency": {
    "enum": [
     "USD",
     "EUR",
     "GBP",
     "INR"
    ]
   }
  },
  "required": [
   "seller",
   "invoice_number",
   "issued",
   "lines",
   "total",
   "currency"
  ],
  "additionalProperties": false
 },
 "question": "Fill in every field from the text.",
 "answer": {
  "seller": "Harbor Supply",
  "invoice_number": "INV-20418",
  "issued": "3333-02-20",
  "lines": [
   {
    "description": "Desk lamps",
    "quantity": 12,
    "unit_price": 18.4
   },
   {
    "description": "Packing tape",
    "quantity": 40,
    "unit_price": 2.15
   }
  ],
  "total": 317.55,
  "currency": "EUR"
 },
 "fields": [
  {
   "path": "seller",
   "value": "Harbor Supply",
   "doubt": 0.07275881200664304,
   "raw_min": 0.985703184122443,
   "blocked_max": 0.0001,
   "top_blocked": 0.0,
   "in_source": true,
   "words_in_source": 1.0,
   "is_string": true,
   "is_number": false
  },
  {
   "path": "invoice_number",
   "value": "INV-20418",
   "doubt": 0.057682907258475774,
   "raw_min": 0.9904459328972159,
   "blocked_max": 0.0001,
   "top_blocked": 0.0,
   "in_source": true,
   "words_in_source": 1.0,
   "is_string": true,
   "is_number": false
  },
  {
   "path": "issued",
   "value": "3333-02-20",
   "doubt": 0.9522617350236086,
   "raw_min": 1.2018060475359554e-05,
   "blocked_max": 1.0,
   "top_blocked": 1.0,
   "in_source": false,
   "words_in_source": 0.0,
   "is_string": true,
   "is_number": false
  },
  {
   "path": "lines[0].description",
   "value": "Desk lamps",
   "doubt": 0.1734594479735472,
   "raw_min": 0.7887546261322622,
   "blocked_max": 0.0003,
   "top_blocked": 0.0,
   "in_source": true,
   "words_in_source": 1.0,
   "is_string": true,
   "is_number": false
  },
  {
   "path": "lines[0].quantity",
   "value": 12,
   "doubt": 0.08750667979603502,
   "raw_min": 0.9966057734548976,
   "blocked_max": 0.0,
   "top_blocked": 0.0,
   "in_source": true,
   "words_in_source": 1.0,
   "is_string": false,
   "is_number": true
  },
  {
   "path": "lines[0].unit_price",
   "value": 18.4,
   "doubt": 0.13856151917380263,
   "raw_min": 0.9941173708205961,
   "blocked_max": 0.0,
   "top_blocked": 0.0,
   "in_source": true,
   "words_in_source": 0.5,
   "is_string": false,
   "is_number": true
  },
  {
   "path": "lines[1].description",
   "value": "Packing tape",
   "doubt": 0.2820523014765669,
   "raw_min": 0.8773055005547178,
   "blocked_max": 0.0001,
   "top_blocked": 0.0,
   "in_source": true,
   "words_in_source": 1.0,
   "is_string": true,
   "is_number": false
  },
  {
   "path": "lines[1].quantity",
   "value": 40,
   "doubt": 0.09378081207496751,
   "raw_min": 0.9971042009381119,
   "blocked_max": 0.0,
   "top_blocked": 0.0,
   "in_source": true,
   "words_in_source": 1.0,
   "is_string": false,
   "is_number": true
  },
  {
   "path": "lines[1].unit_price",
   "value": 2.15,
   "doubt": 0.4290809877096459,
   "raw_min": 0.9846195067517329,
   "blocked_max": 0.0015,
   "top_blocked": 0.0,
   "in_source": true,
   "words_in_source": 1.0,
   "is_string": false,
   "is_number": true
  },
  {
   "path": "total",
   "value": 317.55,
   "doubt": 0.06398766983294706,
   "raw_min": 0.9809831459926365,
   "blocked_max": 0.0,
   "top_blocked": 0.0,
   "in_source": true,
   "words_in_source": 1.0,
   "is_string": false,
   "is_number": true
  },
  {
   "path": "currency",
   "value": "EUR",
   "doubt": 0.7415855713318926,
   "raw_min": 0.652594057988487,
   "blocked_max": 0.0086,
   "top_blocked": 0.0,
   "in_source": false,
   "words_in_source": 0.0,
   "is_string": true,
   "is_number": false
  }
 ],
 "model": "Qwen/Qwen2.5-0.5B-Instruct"
};
